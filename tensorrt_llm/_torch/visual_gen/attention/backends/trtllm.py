# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""
Diffusion TRTLLM Attention Backend

Wraps TrtllmAttention with simplified metadata for visual generation (diffusion) models.
Handles the specifics of no-KV-cache operation and fused QKV requirements.
"""

import functools
import math
from typing import TYPE_CHECKING, Optional, Union

import torch

from tensorrt_llm._utils import get_sm_version, torch_dtype_to_binding
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import (
    BaseQuantAttentionConfig,
    QuantAttentionConfig,
    SageQuantAttentionConfig,
    VCQuantAttentionConfig,
)

from .dense_fp8 import DenseFp8Attention, dense_fp8_serves

if TYPE_CHECKING:
    from ....attention.backends.prims_ts.vc_attention.quantization import (
        VCAttentionOperands,
        VCAttentionPreprocessor,
    )

from ....attention.backends.interface import (
    AttentionForwardArgs,
    AttentionRuntimeFeatures,
    PredefinedAttentionMask,
)
from ....attention.backends.sparse.params import SparseBackendForwardArgs, SparseParams
from ....attention.backends.sparse.timestep_phase import graph_phase_for_timestep
from ....attention.backends.trtllm import TrtllmAttention as BaseTrtllmAttention
from ....attention.backends.trtllm import TrtllmAttentionMetadata as BaseTrtllmAttentionMetadata
from ....metadata import KVCacheParams
from ...cache import BlockCausalKVCacheManager, ForwardPlan
from ...cuda_graph_runner import resolved_extra_key
from .interface import AttentionBackend, AttentionTensorLayout, as_fused_qkv, is_fused_qkv


def vc_smooth_phase(denoise_step: Optional[tuple[int, int]]) -> Optional[int]:
    """Return the V-Smooth phase of a denoising step for the CUDA graph key.

    ``VCAttentionPreprocessor.prepare`` chooses its path from the step alone,
    so a graph captured at one step is only valid for steps on the same path.
    3 starts the generation cold at step 0, 2 regroups from the current
    centroids, 1 keeps the grouping and demeans V, 0 runs the plain per-channel
    E4M3 V after the window. ``None`` means no denoising step is active; CUDA
    Graph runners omit their phase key part in that case. The schedule
    constants are the defaults the layer-owned preprocessor runs with.
    """
    if denoise_step is None:
        return None
    from ....attention.backends.prims_ts.vc_attention.quantization import (
        VC_PERM_REFRESH_EVERY,
        VC_SMOOTH_STEP_FRACTION,
    )

    step, num_steps = denoise_step
    if step >= math.ceil(VC_SMOOTH_STEP_FRACTION * num_steps):
        return 0
    if step == 0:
        return 3
    return 2 if step % VC_PERM_REFRESH_EVERY == 0 else 1


# The preprocessor path each phase replays. The captured graph then records
# no step bookkeeping and the cold start no random draw.
VC_PHASE_MODES = {3: "cold", 2: "warm", 1: "keep", 0: "plain"}


def prepare_vc_operands(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    qk_fp8: bool,
    repair_budget: float,
    preprocessor: Optional["VCAttentionPreprocessor"],
    denoise_step: Optional[tuple[int, int]],
    grouped_tokens: Optional[tuple[int, int]] = None,
    mode: Optional[str] = None,
) -> "VCAttentionOperands":
    """Quantize ``[B, S, H, D]`` bf16 Q, K and V for one VC-Attention forward.

    With a repair budget the highest-residual tokens are appended as V repair
    rows. Otherwise the layer-owned ``preprocessor`` groups the value tokens
    and splits V into tile means and E4M3 residuals on the V-Smooth schedule
    given by ``denoise_step``. ``grouped_tokens`` is the ``(start, stop)`` token
    range the grouping covers. In a joint sequence the range holds the video
    tokens. The other tokens follow in input order. ``None`` groups the whole
    sequence. ``mode`` names the preprocessor path (``cold``, ``warm``, ``keep``
    or ``plain``) in place of the step, as the CUDA graph runner's phase does.
    Under QK8 ``q`` is rotated and quantized too.
    """
    from ....attention.backends.prims_ts.vc_attention.quantization import vc_quantize_repair

    vc_q = q if qk_fp8 else None
    if repair_budget:
        return vc_quantize_repair(k, v, budget=repair_budget, q=vc_q)
    if preprocessor is None:
        raise ValueError("the tile-mean VC-Attention recipe needs a preprocessor")
    return preprocessor.prepare(
        k, v, q=vc_q, denoise_step=denoise_step, grouped_tokens=grouped_tokens, mode=mode
    )


@functools.lru_cache(maxsize=None)
def _paged_context_kernel_exists(
    head_dim: int, dtype: torch.dtype, tokens_per_page: int, device: int
) -> bool:
    """Whether this build has a fused paged context attention kernel for this head size,
    K/V and output dtype and page size on ``device``'s GPU. Which page sizes exist
    depends on the GPU family and on the kernels compiled in, so the build is asked.
    The lookup probes a causal configuration; the full-attention kernels the cache path
    runs come from the same kernel sets. A missing kernel would make the op fall back to
    an unfused path that ignores the cached keys, so callers refuse instead."""
    with torch.cuda.device(device):
        # The lookup loads cubins through the driver, which needs a current context.
        torch.empty(1, device="cuda")
        binding = torch_dtype_to_binding(dtype)
        return bool(
            thop.fused_context_fmha_kernel_exists(head_dim, binding, tokens_per_page, binding)
        )


class TrtllmAttentionMetadata:
    """
    Simplified metadata adapter for diffusion models using TRTLLM backend.

    Lazy initialization with auto-growing capacity:
    - Metadata created only when capacity needs increase
    - prepare() called only when seq_lens actually change
    - Automatically reallocates when batch_size or seq_len exceeds current capacity

    Args:
        device: Target device for tensors.
        attention_metadata_state: Mutable model-scoped state shared by all
            attention layers in one model instance.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        attention_metadata_state: Optional[dict] = None,
    ):
        self.device = device or torch.device("cuda")
        if attention_metadata_state is None:
            raise ValueError(
                "TRTLLM attention requires `attention_metadata_state` to be provided "
                "by visual-gen config for model-scoped metadata sharing."
            )
        self._metadata_state = attention_metadata_state

        # Lazily created BaseTrtllmAttentionMetadata objects. Diffusion blocks
        # can launch video and audio attention back-to-back with different
        # sequence lengths, so keep separate metadata buffers per shape instead
        # of mutating one shared object while kernels may still be in flight.
        self._metadata_cache = self._metadata_state.setdefault("metadata_cache", {})
        self._metadata: Optional[BaseTrtllmAttentionMetadata] = None

        # Track prepared state
        self._cached_seq_lens: Optional[torch.Tensor] = None
        self._prepared = False

    def _needs_prepare(self, batch_size: int, seq_lens: torch.Tensor) -> bool:
        """Check if we need to call prepare() (current request seq_lens or shared metadata object seq_lens changed).

        Assumes uniform sequence length per batch; if per-sample lengths vary,
        we may need to check seq_lens tensor instead.

        In addition, multiple visual gen attention modules share one metadata object.  A
        different module may have prepared it for another sequence length even
        when this wrapper's local cached seq_lens are unchanged.
        """
        if not self._prepared:
            return True
        if self._cached_seq_lens is None:
            return True
        if self._cached_seq_lens.shape[0] != batch_size:
            return True
        if not torch.equal(self._cached_seq_lens[:batch_size], seq_lens):
            return True

        metadata = self._metadata
        if metadata is None:
            return True
        if getattr(metadata, "num_contexts", None) != batch_size:
            return True

        max_seq_len = seq_lens.max().item()
        if getattr(metadata, "max_seq_len", None) != max_seq_len:
            return True

        metadata_seq_lens = getattr(metadata, "seq_lens", None)
        if metadata_seq_lens is None or metadata_seq_lens.shape[0] < batch_size:
            return True
        if not torch.equal(metadata_seq_lens[:batch_size].to(seq_lens.device), seq_lens):
            return True

        return False

    def _create_metadata(self, batch_size: int, max_seq_len: int) -> None:
        """Create new metadata with given capacity."""
        self._metadata = BaseTrtllmAttentionMetadata(
            max_num_requests=batch_size,
            max_num_tokens=batch_size * max_seq_len,
            max_num_sequences=batch_size,
            kv_cache_manager=None,  # No KV cache for diffusion
            mapping=Mapping(),
            runtime_features=AttentionRuntimeFeatures(),
        )
        self._prepared = False  # Reset prepare state on new metadata

    def _select_cached_metadata(self, cached) -> None:
        self._metadata = cached["metadata"]
        self._prepared = cached["prepared"]
        self._cached_seq_lens = cached["seq_lens"]

    def prepare(
        self,
        batch_size: int,
        seq_lens: Union[int, torch.Tensor],
    ) -> BaseTrtllmAttentionMetadata:
        """
        Prepare metadata for a forward pass.

        Lazy behavior:
        - Creates metadata only when capacity needs increase
        - Calls prepare() only when (batch_size, max_seq_len) actually change
        """
        if isinstance(seq_lens, int):
            seq_lens_tensor = torch.full((batch_size,), seq_lens, dtype=torch.int32)
        else:
            seq_lens_tensor = seq_lens.to(dtype=torch.int32)
        max_seq_len = seq_lens_tensor.max().item()
        # Keep CUDA graph-captured metadata buffers stable per batch/seq-lens shape.
        cache_key = (batch_size, tuple(int(x) for x in seq_lens_tensor.tolist()))

        cached = self._metadata_cache.get(cache_key)
        if cached is None:
            self._create_metadata(batch_size, max_seq_len)
            cached = {
                "metadata": self._metadata,
                "prepared": False,
                "seq_lens": None,
            }
            self._metadata_cache[cache_key] = cached

        self._select_cached_metadata(cached)

        if self._needs_prepare(batch_size, seq_lens_tensor):
            cached_seq_lens = seq_lens_tensor.clone()
            self._metadata.seq_lens = cached_seq_lens
            self._metadata.num_contexts = batch_size
            self._metadata.max_seq_len = max_seq_len
            self._metadata.request_ids = list(range(batch_size))
            self._metadata.prepare()

            # Cache per-shape state without sharing the tensor across entries.
            cached["prepared"] = True
            cached["seq_lens"] = cached_seq_lens

            self._select_cached_metadata(cached)

        return self._metadata

    def prepare_with_kv_cache(
        self, kv_cache: BlockCausalKVCacheManager, num_causal_blocks: int, causal_block_size: int
    ) -> BaseTrtllmAttentionMetadata:
        """Metadata over ``kv_cache``: ``num_causal_blocks`` context requests of
        ``causal_block_size`` tokens, request ``i`` with the fixed region, its window
        and the ``i`` earlier causal blocks already cached (``kv_cache.cached_tokens``).
        All requests are the one sequence; each reads its own causal block's page list
        (``kv_cache.causal_block_offsets``).

        One object per (spec, causal block count and size), stored on the cache
        (``kv_cache.attention_metadata``) and shared by every layer that attends over it;
        ``BlockCausalKVCacheManager.shutdown`` drops it. It is built once, eagerly, and
        then bound to the cache's own device tensors: the page offsets and the
        per-causal-block key counts read by kernel are owned by the cache, rewritten in place by
        ``commit``. So nothing here changes after a commit, and a CUDA graph captured
        around the forward replays correctly with no refresh. The host-side lengths taken
        by the op are upper bounds fixed by the spec.

        ``prepare()`` runs exactly once, when the object is built. Right after it, four
        fields are replaced: ``kv_cache_block_offsets`` and ``kv_lens_cuda_runtime`` by
        views of the cache's device tensors, ``kv_lens_runtime`` and
        ``host_total_kv_lens`` by ``kv_cache.max_keys_per_causal_block``. Every other field keeps
        the value ``prepare()`` computed.

        Mapping onto the LLM attention metadata: each causal block is one context
        request whose cached past is the fixed region and its window.
        - ``chunked_prefill=True`` makes each causal block attend to the cached tokens
          (the fixed region, its window and the earlier causal blocks), not only to its
          own.
        - ``max_num_requests = max_num_sequences = max_causal_blocks``: one request per
          causal block, sized for the most causal blocks the spec declares for one
          forward. At the Cosmos spec that is 4: 1 per denoising forward, 4 in the clean
          pass.
        Unlike LLM chunked prefill, the requests are synthetic (no ``LlmRequest``) and
        all carry request id 0, the mask is FULL within a causal block, and the past is
        bounded by the window rather than a growing prefix. The total video length is
        never needed: ``num_causal_blocks`` counts causal blocks per forward.
        """
        cache_key = ("trtllm", kv_cache.spec, num_causal_blocks, causal_block_size)
        cached = kv_cache.attention_metadata.get(cache_key)
        if cached is not None:
            return cached
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "K/V cache attention metadata first needed during CUDA graph capture; "
                "run the forward eagerly once before capturing"
            )
        n, size = num_causal_blocks, causal_block_size
        metadata = BaseTrtllmAttentionMetadata(
            max_num_requests=kv_cache.max_causal_blocks,
            max_num_tokens=kv_cache.max_staged_tokens,
            max_num_sequences=kv_cache.max_causal_blocks,
            kv_cache_manager=kv_cache,
            mapping=kv_cache.mapping,
            runtime_features=AttentionRuntimeFeatures(chunked_prefill=True),
        )
        metadata.seq_lens = torch.full((n,), size, dtype=torch.int32)
        metadata.num_contexts = n
        metadata.request_ids = kv_cache.request_ids(n)
        metadata.prompt_lens = [size] * n
        # One ordinary prepare() allocates the metadata's buffers; what it fills in is
        # then replaced by the cache's own tensors below.
        metadata.kv_cache_params = KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=kv_cache.cached_tokens(size)[:n]
        )
        kv_cache.set_causal_block_size(size)
        metadata.prepare()
        # Each causal block's page list holds the fixed region, its window, the earlier
        # causal blocks and then its own tokens; the kernel writes the causal block right
        # after the cached count, inside its private pages. Both tensors are the cache's.
        metadata.kv_cache_block_offsets = kv_cache.causal_block_offsets(size)[:, :n]
        metadata.kv_lens_cuda_runtime = kv_cache.causal_block_lengths(size)[1][:n]
        # Actual per-causal-block lengths come from the device tensor above. The host
        # upper bound holds for every open of the spec, whatever prefix it pins, so this
        # metadata and captured graphs stay valid across reopens.
        bound = kv_cache.max_keys_per_causal_block
        metadata.kv_lens_runtime = torch.full((n,), bound, dtype=torch.int32)
        metadata.host_total_kv_lens[0] = n * bound
        metadata.host_total_kv_lens[1] = 0
        kv_cache.attention_metadata[cache_key] = metadata
        return metadata


class TrtllmAttention(BaseTrtllmAttention, AttentionBackend):
    """
    TRTLLM Attention wrapper for diffusion models.

    Handles:
    - Fused QKV requirement for TRTLLM kernel (used when no quant_attention_config is provided)
    - Metadata creation and preparation
    - No KV cache operation
    - SageAttention per-block QKV quantization (a SageQuantAttentionConfig as quant_attention_config,
      requires unfused QKV)
    - Per-tensor FP8 recipes (a QuantAttentionConfig as quant_attention_config, requires unfused QKV)
      on PrimTS, or on the trtllm-gen dense FP8 kernels (``DenseFp8Attention``) on SM107
    - VC-Attention recipes (a VCQuantAttentionConfig as quant_attention_config, requires unfused QKV)
    - Separate-QKV forwarding for generic block-sparse attention and backends that reject fused QKV
    """

    # Dense FP8 path of the layer; ``__init__`` sets it for per-tensor FP8 layers on SM107.
    _dense_fp8: Optional[DenseFp8Attention] = None
    _dense_fp8_prequantized: bool = False
    _dense_fp8_fp8_output: bool = False

    def __init__(
        self,
        layer_idx: int = 0,
        num_heads: int = 8,
        head_dim: int = 64,
        num_kv_heads: Optional[int] = None,
        quant_config: Optional[QuantConfig] = None,
        dtype: Optional[torch.dtype] = None,
        max_batch_size: int = 16,
        max_seq_len: int = 4096,
        quant_attention_config: Optional[BaseQuantAttentionConfig] = None,
        attention_metadata_state: Optional[dict] = None,
        sparse_params: Optional[SparseParams] = None,
    ):
        num_kv_heads = num_kv_heads or num_heads
        if attention_metadata_state is None:
            raise ValueError(
                "TRTLLM attention requires `attention_metadata_state` to be provided "
                "by visual-gen config for model-scoped metadata and plan sharing."
            )

        super().__init__(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            quant_config=quant_config,
            sparse_params=sparse_params,
            dtype=dtype,
        )

        # TRTLLM expects flat [B*S, H*D] format
        self._preferred_layout = AttentionTensorLayout.NHD
        self._dtype = dtype

        self.metadata = TrtllmAttentionMetadata(
            attention_metadata_state=attention_metadata_state,
        )

        self.quant_attention_config = quant_attention_config
        # Per-tensor FP8 dense self-attention on SM107 runs on the trtllm-gen dense FP8 kernels,
        # for BF16 Q/K/V (``forward``) and for Q/K/V an FP8 producer quantized (``forward_fp8``).
        self._dense_fp8 = DenseFp8Attention.create(
            num_heads,
            num_kv_heads,
            head_dim,
            quant_attention_config,
            has_sparse_attention=sparse_params is not None,
            q_scaling=self.q_scaling,
        )
        self._dense_fp8_prequantized = (
            self._dense_fp8 is not None and self._dense_fp8.supports_prequantized()
        )
        self._dense_fp8_fp8_output = self._dense_fp8_prequantized and (
            self._dense_fp8.supports_prequantized(fp8_output=True)
        )
        # The tile-mean VC-Attention recipe keeps its value grouping between denoising
        # steps in preprocessors owned by this layer. _vc_preprocessor keeps the grouping of
        # every K/V shape the CUDA graph runner prepared (probe, warmup, capture), as the
        # captured graphs read those buffers by address; eager calls at those shapes use it
        # too. Eager calls at other shapes (graphs off, a shape warmup did not cover, a
        # FLUX.2 edit) use _vc_eager_preprocessor, which keeps the current shape's only.
        self._vc_preprocessor: Optional["VCAttentionPreprocessor"] = None
        self._vc_eager_preprocessor: Optional["VCAttentionPreprocessor"] = None
        # The K/V shapes the runner prepared, and the one the eager preprocessor holds.
        self._vc_graph_shapes: set[tuple[int, int, int]] = set()
        self._vc_shape: Optional[tuple[int, int, int]] = None
        if isinstance(quant_attention_config, VCQuantAttentionConfig):
            if sparse_params is not None:
                raise ValueError("VC-Attention does not compose with sparse attention.")
            if not any(fmha.supports_vc_attention for fmha in self._fmha_manager.fmha_libs):
                raise RuntimeError(
                    "The VC-Attention recipe needs the PrimTS FMHA library "
                    "(TLLM_FMHA_LIBS=+prims_ts), which is not enabled or not available on this "
                    "platform."
                )
            if not quant_attention_config.repair_budget:
                from ....attention.backends.prims_ts.vc_attention.quantization import (
                    VCAttentionPreprocessor,
                )

                self._vc_preprocessor = VCAttentionPreprocessor()
                self._vc_eager_preprocessor = VCAttentionPreprocessor()
        elif (
            isinstance(quant_attention_config, QuantAttentionConfig)
            and self._dense_fp8 is None
            and not any(fmha.supports_per_tensor_fp8 for fmha in self._fmha_manager.fmha_libs)
        ):
            if dense_fp8_serves(quant_attention_config, sparse_params is not None):
                raise RuntimeError(
                    "No trtllm-gen dense FP8 kernel serves this layer's heads "
                    f"(num_heads={num_heads}, num_kv_heads={num_kv_heads}, "
                    f"head_dim={head_dim}) on SM{get_sm_version()}."
                )
            raise RuntimeError(
                "The per-tensor FP8 attention recipe needs the PrimTS FMHA library "
                "(TLLM_FMHA_LIBS=+prims_ts), which is not enabled or not available on this "
                "platform."
            )
        # Compiled callers guard on this flag; testing layer_idx per call would specialize, and
        # recompile, the attention frames for every layer.
        self.is_dense_layer = self.layer_idx in self.dense_layers

    @property
    def timestep_cutoff(self) -> Optional[float]:
        """Normalized timestep below which the sparse algorithm is enabled, if any."""

        return getattr(self.sparse_params, "disabled_until_timestep", None)

    @property
    def dense_layers(self) -> frozenset[int]:
        """Layer indices that always run dense attention."""

        return getattr(self.sparse_params, "dense_layers", frozenset())

    @torch.compiler.disable
    def _sparse_attn_phase(self, timestep: object) -> Optional[int]:
        """Return the dense (0) or sparse (1) phase of this call, or ``None``.

        The phase belongs to the transformer call, not to the layer: every layer
        of one call sees the same timestep and the same cutoff. The CUDA graph
        runner resolves it once per call on the host and publishes it during
        warmup and capture, so capture never reads the timestep tensor. Eager
        calls outside the runner derive it from the timestep. Layers without a
        timestep cutoff have no phase.
        """

        if self.timestep_cutoff is None:
            return None
        phase = resolved_extra_key("sparse_attn_phase")
        if phase is None:
            phase = graph_phase_for_timestep(timestep, disabled_until_timestep=self.timestep_cutoff)
        return phase

    @torch.compiler.disable
    def _vc_operands(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        batch_size: int,
        seq_len: int,
        kv_seq_len: int,
        timestep: object,
        grouped_tokens: Optional[tuple[int, int]] = None,
    ) -> "VCAttentionOperands":
        """Prepare the VC-Attention operands of this call from compact Q, K and V.

        The denoising step comes from the pipeline through the shared attention
        metadata state, so the V-Smooth window is a fraction of the schedule's
        steps on any scheduler. Under the CUDA graph runner the host resolved
        phase names the preprocessor path. Capture must not record the step.
        Eager calls at a K/V shape the runner prepared name the path by their
        step's phase too. Eager calls at other shapes keep their grouping in a
        separate preprocessor.
        """
        del timestep
        quant_cfg = self.quant_attention_config
        assert isinstance(quant_cfg, VCQuantAttentionConfig)
        denoise_step = mode = None
        preprocessor = self._vc_preprocessor
        if preprocessor is not None:
            shape = (batch_size, kv_seq_len, self.num_kv_heads)
            phase = resolved_extra_key("vc_smooth_phase")
            if phase is not None:
                self._vc_graph_shapes.add(shape)
                if shape == self._vc_shape:
                    # The runner's preprocessor groups this shape from now on, and eager calls
                    # at it use that one: drop the eager copy.
                    from ....attention.backends.prims_ts.vc_attention.quantization import (
                        VCAttentionPreprocessor,
                    )

                    self._vc_eager_preprocessor = VCAttentionPreprocessor()
                    self._vc_shape = None
                mode = VC_PHASE_MODES[phase]
                # The runner warms a new graph up with eager calls before the
                # capture. A warm refresh in those calls would advance the
                # grouping once per call. The warm-up keeps the grouping. The
                # first run of the graph then equals a replay.
                if mode == "warm" and not torch.cuda.is_current_stream_capturing():
                    mode = "keep"
            else:
                denoise_step = self.metadata._metadata_state.get("denoise_step")
                # Eager calls at a shape the runner prepared share its grouping, which the
                # captured regrouping steps refresh, so they see the grouping graphs off
                # would. They pass the mode of their step's phase, as the graphs do (a warm
                # step refreshes, as these are the real calls), so the runner's preprocessor
                # never sees a step, which would start an extra regroup per request. Other
                # shapes keep one eager grouping, apart from the runner's.
                if shape in self._vc_graph_shapes:
                    mode = VC_PHASE_MODES.get(vc_smooth_phase(denoise_step))
                    denoise_step = None
                else:
                    if self._vc_shape is not None and shape != self._vc_shape:
                        from ....attention.backends.prims_ts.vc_attention.quantization import (
                            VCAttentionPreprocessor,
                        )

                        self._vc_eager_preprocessor = VCAttentionPreprocessor()
                    self._vc_shape = shape
                    preprocessor = self._vc_eager_preprocessor
        return prepare_vc_operands(
            q.view(batch_size, seq_len, self.num_heads, self.head_dim),
            k.view(batch_size, kv_seq_len, self.num_kv_heads, self.head_dim),
            v.view(batch_size, kv_seq_len, self.num_kv_heads, self.head_dim),
            qk_fp8=quant_cfg.qk_dtype == "fp8",
            repair_budget=quant_cfg.repair_budget,
            preprocessor=preprocessor,
            denoise_step=denoise_step,
            grouped_tokens=grouped_tokens,
            mode=mode,
        )

    def should_use_sparse(self, sparse_attn_phase: Optional[int]) -> bool:
        """Return whether this layer runs its sparse path in ``sparse_attn_phase``.

        Dense layers never do. Otherwise only the dense prefix (phase 0) is
        dense; a call without a phase (no cutoff or no timestep) is sparse.
        """

        if self.is_dense_layer:
            return False
        return sparse_attn_phase != 0

    # Needed to work with torch compile cause of attention metadata
    # make attn metadata as input for it to work
    @torch.compiler.disable
    def _prepare_metadata(self, batch_size: int, seq_len: int):
        return self.metadata.prepare(batch_size, seq_len)

    @torch.compiler.disable
    def _prepare_kv_cache_metadata(
        self, kv_cache: BlockCausalKVCacheManager, num_causal_blocks: int, causal_block_size: int
    ):
        return self.metadata.prepare_with_kv_cache(kv_cache, num_causal_blocks, causal_block_size)

    @torch.compile
    def _concat_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        batch_size: int,
        seq_len: int,
        kv_seq_len: int,
    ):
        # Separate Q, K, V provided - fuse them
        q = q.view(batch_size * seq_len, -1)
        k = k.view(batch_size * kv_seq_len, -1)
        v = v.view(batch_size * kv_seq_len, -1)
        qkv = torch.cat([q, k, v], dim=-1)
        return qkv

    @torch.compile
    def _compact_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        batch_size: int,
        seq_len: int,
        kv_seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Separate Q, K, V stay separate - compact each into a contiguous token-major matrix.
        # Slices of a fused QKV projection are strided; the compiled copy keeps them on a
        # vectorized kernel, while already contiguous inputs pass through without a copy.
        q = q.reshape(batch_size * seq_len, -1).contiguous()
        k = k.reshape(batch_size * kv_seq_len, -1).contiguous()
        v = v.reshape(batch_size * kv_seq_len, -1).contiguous()
        return q, k, v

    @torch.compiler.disable
    def _forward_padded_self_attention(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        valid_seq_len: int,
        timestep: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Attend to one valid prefix shared by every batch row.

        Ulysses still needs the padded output shape for its return collective.
        The caller validates the prefix layout before passing its host length.
        """
        batch_size, seq_len = q.shape[:2]
        if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
            raise ValueError("valid_seq_len must be a host integer in [0, sequence length].")
        if valid_seq_len == seq_len:
            return self.forward(q, k, v, batch_size, seq_len, timestep=timestep)
        if valid_seq_len == 0:
            return q.new_zeros((batch_size, seq_len, self.num_heads * self.head_dim))
        output = self.forward(
            q=q[:, :valid_seq_len].contiguous(),
            k=k[:, :valid_seq_len].contiguous() if k is not None else None,
            v=v[:, :valid_seq_len].contiguous() if v is not None else None,
            batch_size=batch_size,
            seq_len=valid_seq_len,
            timestep=timestep,
        )
        return torch.nn.functional.pad(output, (0, 0, 0, seq_len - valid_seq_len))

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        batch_size: int,
        seq_len: int,
        attention_mask: PredefinedAttentionMask = PredefinedAttentionMask.FULL,
        seq_len_kv: Optional[int] = None,
        sparse_backend_args: Optional[SparseBackendForwardArgs] = None,
        timestep: Optional[torch.Tensor] = None,
        kv: Optional[ForwardPlan] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        discard_padded_queries: bool = False,
        valid_seq_len: Optional[int] = None,
        grouped_tokens: Optional[tuple[int, int]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass with automatic metadata handling.

        Dimensions are derived from tensor shapes (NHD layout: ``[B, S, H, D]``).

        For diffusion models, expects:
        - Fused QKV: q contains [Q, K, V] concatenated, k and v are None
            - does not support SageAttention or block-sparse routes
        - OR separate Q, K, V which:
            - for regular TRTLLM attention, will be fused internally
            - for SageAttention, block-sparse routes, and the sparse calls of
              backends that reject fused QKV, will be passed to the core as
              separate tensors; the dense-layer and dense-phase calls of those
              backends are fused internally like regular attention

        Args:
            q: Query tensor [B, S, H, D] or fused QKV [B, S, H_qkv, D]
            k: Key tensor [B, S_kv, H_kv, D] or None if fused
            v: Value tensor [B, S_kv, H_kv, D] or None if fused
            batch_size: Batch size
            seq_len: Query length ``S`` used for metadata and reshaping, padding included.
            attention_mask: Attention mask type
            seq_len_kv: Sequence length for K/V (for cross-attention, defaults to seq_len)
            sparse_backend_args: Module-predicted sparse inputs handed to the core
                prediction hooks. A ``block_sparse_inputs`` payload selects the
                generic block-sparse FMHA.
            timestep: Denoising timestep consumed by the sparse prediction hooks.
            kv: A ``ForwardPlan`` from a ``BlockCausalKVCacheManager``. When given,
                ``k``/``v`` are the new tokens only: the fused kernel writes them at
                ``staging_offset`` and attends over everything cached before them plus
                themselves, full within a causal block and causal across causal blocks.
                The first ``kv.num_tokens`` rows are real; rows past them are padding,
                neither cached nor attended, and output zero. ``batch_size`` must be 1.
                Sparse attention is not supported on this path.
            key_padding_mask: Ignored, preserving legacy TRTLLM behavior. Callers
                opting into prefix trimming must supply valid_seq_len instead.
            discard_padded_queries: Opt in to valid-prefix dense self-attention.
                Caller guarantees padded query rows are unused; their outputs
                are zero-filled.
            valid_seq_len: Host length of the contiguous valid prefix, identical
                for every batch row, in the global sequence after Ulysses exchange.
                Required when opting into padding. The caller must validate
                trailing padding; arbitrary masks and unequal lengths are unsupported.
            grouped_tokens: Under VC-Attention, the ``(start, stop)`` token range the
                value grouping covers. In a joint sequence the range holds the video
                tokens. The text or audio tokens follow them in input order. ``None``
                groups the whole sequence.
            **kwargs: Additional backend-specific arguments.

        Returns:
            Output tensor [B, S, H*D]
        """
        if discard_padded_queries and (valid_seq_len is not None or key_padding_mask is not None):
            if (
                kv is not None
                or attention_mask != PredefinedAttentionMask.FULL
                or seq_len_kv not in (None, seq_len)
                or self.quant_attention_config is not None
                or sparse_backend_args is not None
                or self.sparse_params is not None
            ):
                raise ValueError(
                    "TRTLLM padding requires dense self-attention with discarded padded queries."
                )
            return self._forward_padded_self_attention(q, k, v, valid_seq_len, timestep)
        if kv is not None:
            if sparse_backend_args is not None:
                raise NotImplementedError("Sparse attention is not supported over a K/V cache.")
            output = self._forward_with_kv_cache(q, k, v, batch_size, kv, attention_mask)
            return output.view(1, q.shape[1], -1)
        sparse_attn_phase = self._sparse_attn_phase(timestep)
        block_sparse_inputs = (
            sparse_backend_args.block_sparse_inputs if sparse_backend_args is not None else None
        )
        # A backend that predicts routes inside the core needs separate Q, K and
        # V only on the calls that run its sparse path. Its dense-layer and
        # dense-phase calls take the fused path: the TRTLLM kernel serves dense
        # self-attention from fused QKV only.
        use_separate_qkv = (
            block_sparse_inputs is not None
            or self.quant_attention_config is not None
            or (not self.support_fused_qkv() and self.should_use_sparse(sparse_attn_phase))
        )
        if use_separate_qkv and (k is None or v is None):
            raise ValueError("This TRTLLM attention call requires separate q, k, and v tensors.")

        kv_seq_len = seq_len_kv if seq_len_kv is not None else seq_len
        if (
            self._dense_fp8 is not None
            and attention_mask == PredefinedAttentionMask.FULL
            and kv_seq_len == seq_len
            and sparse_backend_args is None
            and q.dtype == torch.bfloat16
        ):
            q, k, v = self._compact_qkv(q, k, v, batch_size, seq_len, kv_seq_len)
            output = self._dense_fp8.run(q, k, v, batch_size, seq_len)
            return output.view(batch_size, seq_len, -1)
        prepared_metadata = self._prepare_metadata(batch_size, seq_len)
        quantization_kwargs = {}
        if use_separate_qkv:
            q, k, v = self._compact_qkv(q, k, v, batch_size, seq_len, kv_seq_len)
            quant_cfg = self.quant_attention_config
            if isinstance(quant_cfg, VCQuantAttentionConfig):
                quantization_kwargs = {
                    "vc_attention": True,
                    "vc_operands": self._vc_operands(
                        q, k, v, batch_size, seq_len, kv_seq_len, timestep, grouped_tokens
                    ),
                }
            elif isinstance(quant_cfg, SageQuantAttentionConfig):
                quantization_kwargs = {
                    "sage_attn_num_elts_per_blk_q": quant_cfg.q_block_size,
                    "sage_attn_num_elts_per_blk_k": quant_cfg.k_block_size,
                    "sage_attn_num_elts_per_blk_v": 1,
                    "sage_attn_qk_int8": quant_cfg.qk_dtype == "int8",
                    "sage_attn_smooth_k": quant_cfg.smooth_k,
                    "sage_attn_smooth_v": quant_cfg.smooth_v,
                }
            elif quant_cfg is not None:
                # The per-tensor PrimTS recipes: bf16 or fp8 Q/K with per-tensor fp8 V.
                quantization_kwargs = {
                    "qk_fp8_per_tensor": quant_cfg.qk_dtype == "fp8",
                    "v_fp8_per_tensor": True,
                }
        else:
            if k is None and v is None:
                q = q.reshape(batch_size * seq_len, -1)
            else:
                q = self._concat_qkv(q, k, v, batch_size, seq_len, kv_seq_len)
            k = None
            v = None
        output = super().forward(
            q=q,
            k=k,
            v=v,
            metadata=prepared_metadata,
            forward_args=AttentionForwardArgs(
                attention_mask=attention_mask,
                timestep=timestep,
                sparse_attn_phase=sparse_attn_phase,
                sparse_backend_args=sparse_backend_args,
                **quantization_kwargs,
            ),
        )
        return output.view(batch_size, seq_len, -1)

    def _forward_with_kv_cache(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        batch_size: int,
        plan: ForwardPlan,
        attention_mask: PredefinedAttentionMask,
    ) -> torch.Tensor:
        """Attention over the plan's cache with its ``num_tokens`` real new tokens;
        returns ``[S, H*D]`` with zero rows past them."""
        plan.validate()
        kv_cache = plan.cache
        if not isinstance(kv_cache, BlockCausalKVCacheManager):
            raise NotImplementedError(
                f"{type(self).__name__} attends over a BlockCausalKVCacheManager only; got "
                f"{type(kv_cache).__name__}"
            )
        if attention_mask != PredefinedAttentionMask.FULL:
            raise NotImplementedError("K/V cache attention is full attention over the cache.")
        if self.quant_attention_config is not None:
            raise NotImplementedError("K/V cache attention does not combine with SageAttention.")
        if self.sparse_params is not None:
            raise NotImplementedError("K/V cache attention does not combine with sparse attention.")
        packed = None
        if k is None and v is None:
            # ``q`` contains packed QKV [1, S, H + 2*H_kv, D]. The kernel takes it as
            # it is and the cache takes strided K/V slices of it, so nothing is
            # re-concatenated.
            packed = q
            kv_heads = kv_cache.num_kv_heads
            q = packed[:, :, : self.num_heads]
            k = packed[:, :, self.num_heads : self.num_heads + kv_heads]
            v = packed[:, :, self.num_heads + kv_heads :]
        elif k is None or v is None:
            raise ValueError("K/V cache attention needs separate q, k, v, or one packed qkv.")
        elif q.dim() == 4 and is_fused_qkv(q, k, v):
            # q/k/v are slices of one qkv_proj output: hand the kernel that buffer.
            packed = as_fused_qkv(q, k, v).view(q.shape[0], q.shape[1], -1, self.head_dim)
        if not self.support_kv_cache_page_size(kv_cache.tokens_per_page, q.dtype):
            raise NotImplementedError(
                f"This build has no fused paged context attention kernel for "
                f"{kv_cache.tokens_per_page}-token pages with head_dim {self.head_dim} and "
                f"{q.dtype} on this GPU. Build the cache with a page size "
                f"support_kv_cache_page_size() accepts, or use the CUDNN backend."
            )
        batch, num_rows, _, _ = q.shape
        if batch != 1 or batch_size != 1 or k.shape[1] != num_rows:
            raise ValueError(
                "K/V cache attention takes one video: q, k, v of [1, S, heads, head_dim]."
            )
        if k.shape[2] != kv_cache.num_kv_heads:
            raise ValueError(
                f"k has {k.shape[2]} heads but the cache holds {kv_cache.num_kv_heads} per rank."
            )
        if q.shape[2:] != (self.num_heads, self.head_dim) or k.shape[3] != self.head_dim:
            raise ValueError(
                f"q is {tuple(q.shape)}, k is {tuple(k.shape)}; this backend was built for "
                f"{self.num_heads} heads of {self.head_dim}"
            )
        num_tokens = plan.num_tokens
        if num_tokens > num_rows:
            raise ValueError(
                f"the plan's {num_tokens} tokens exceed the {num_rows} rows: it counts the real "
                "tokens; rows past it are padding."
            )
        if num_tokens < num_rows:
            q, k, v = q[:, :num_tokens], k[:, :num_tokens], v[:, :num_tokens]
            if packed is not None:
                packed = packed[:, :num_tokens]
        causal_block_size, num_causal_blocks = plan.causal_block_size, plan.num_causal_blocks
        # The fused kernel writes each causal block's own tokens into its private pages;
        # the shared pages, which later causal blocks and later forwards read, are
        # staged here.
        kv_cache.write_staged(self.layer_idx, k[0], v[0], causal_block_size, own_tokens=False)
        metadata = self._prepare_kv_cache_metadata(kv_cache, num_causal_blocks, causal_block_size)
        if packed is not None:
            qkv = packed.reshape(num_tokens, -1)
        else:
            qkv = torch.cat(
                [q.reshape(num_tokens, -1), k.reshape(num_tokens, -1), v.reshape(num_tokens, -1)],
                dim=-1,
            )
        # FULL is intended: attention within a causal block is full. Causality across
        # causal blocks and against history comes from each causal block's page list
        # and key count.
        output = super().forward(
            q=qkv, k=None, v=None, metadata=metadata, attention_mask=PredefinedAttentionMask.FULL
        )
        if num_tokens == num_rows:
            return output
        full = output.new_empty(num_rows, output.shape[-1])
        full[:num_tokens].copy_(output.view(num_tokens, -1))
        full[num_tokens:].zero_()
        return full

    def accepts_fp8_qkv(self, fp8_output: bool = False) -> bool:
        """Whether the dense FP8 kernels take prequantized Q/K/V (and write e4m3 output)."""
        return self._dense_fp8_fp8_output if fp8_output else self._dense_fp8_prequantized

    def defer_fp8_rescale(self, enabled: bool) -> bool:
        """Let ``forward_fp8`` calls with ``defer_rescale`` defer the dense FP8 output rescale on
        the prequantized path where a kernel takes the deferral for both BF16 and e4m3 output;
        returns whether it is deferred."""
        if not self._dense_fp8_prequantized:
            return False
        dense_fp8 = self._dense_fp8
        dense_fp8.defer_rescale = enabled and all(
            dense_fp8.supports_prequantized(fp8_output=fp8_output, defer_rescale=True)
            for fp8_output in (False, True)
        )
        return dense_fp8.defer_rescale

    def forward_fp8(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v_descale: torch.Tensor,
        batch_size: int,
        seq_len: int,
        out_scale: Optional[torch.Tensor] = None,
        defer_rescale: bool = False,
    ) -> torch.Tensor:
        """[B, S, H, D] e4m3 Q/K/V to [B, S, H, D] BF16, or e4m3 when ``out_scale`` is given;
        ``defer_rescale`` takes the deferred output rescale if ``defer_fp8_rescale`` enabled it."""
        tokens = batch_size * seq_len
        flat = (tokens, self.num_heads, self.head_dim)
        out = self._dense_fp8.run_prequantized(
            q.reshape(flat),
            k.reshape(flat),
            v.reshape(flat),
            v_descale,
            batch_size,
            seq_len,
            out_scale,
            defer_rescale=defer_rescale,
        )
        return out.view(batch_size, seq_len, self.num_heads, self.head_dim)

    @property
    def preferred_layout(self) -> AttentionTensorLayout:
        """Return the preferred tensor layout for this backend."""
        return self._preferred_layout

    def support_fused_qkv(self) -> bool:
        """Standard path fuses QKV; SageAttention path does not."""
        return self.quant_attention_config is None

    @classmethod
    def support_valid_seq_len(cls) -> bool:
        """Dense unquantized self-attention with ``discard_padded_queries`` takes the valid
        prefix; ``key_padding_mask`` is ignored."""
        return True

    def support_kv_cache(self) -> bool:
        return self.quant_attention_config is None and self.sparse_params is None

    def support_kv_cache_page_size(
        self, tokens_per_page: int, dtype: Optional[torch.dtype] = None
    ) -> bool:
        dtype = dtype or self._dtype
        if dtype is None:
            raise ValueError("support_kv_cache_page_size needs a dtype: the backend has none")
        return _paged_context_kernel_exists(
            self.head_dim, dtype, tokens_per_page, torch.cuda.current_device()
        )
