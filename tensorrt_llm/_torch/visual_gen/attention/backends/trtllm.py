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
from collections import OrderedDict
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Optional, Union

import torch

from tensorrt_llm._utils import get_sm_version, torch_dtype_to_binding
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import (
    BaseQuantAttentionConfig,
    QuantAttentionConfig,
    SageQuantAttentionConfig,
    VCQuantAttentionConfig,
)

from .dense_fp8 import DenseFp8Attention, dense_fp8_serves, is_per_tensor_fp8

if TYPE_CHECKING:
    from ....attention.backends.prims_ts.vc_attention.quantization import (
        VCAttentionOperands,
        VCAttentionPreprocessor,
    )

from ....attention.backends.fmha.fallback import FallbackFmha
from ....attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    AttentionRuntimeFeatures,
    PredefinedAttentionMask,
)
from ....attention.backends.sparse.params import SparseBackendForwardArgs, SparseParams
from ....attention.backends.sparse.timestep_phase import graph_phase_for_timestep
from ....attention.backends.trtllm import TrtllmAttention as BaseTrtllmAttention
from ....attention.backends.trtllm import TrtllmAttentionMetadata as BaseTrtllmAttentionMetadata
from ...cache import ForwardPlan, PagedKVTables
from ...cuda_graph_runner import resolved_extra_key
from .interface import AttentionBackend, AttentionTensorLayout
from .paged_rollout import forward_over_paged_rollout
from .utils import evict_lru_unpinned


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
    qk_kwargs = {"qk_dtype": torch.float8_e4m3fn} if qk_fp8 else {}
    return preprocessor.prepare(
        k,
        v,
        q=vc_q,
        denoise_step=denoise_step,
        grouped_tokens=grouped_tokens,
        mode=mode,
        **qk_kwargs,
    )


@functools.lru_cache(maxsize=None)
def _paged_context_kernel_exists(
    head_dim: int, dtype: torch.dtype, tokens_per_page: int, device: int
) -> bool:
    """Whether this build has a fused paged context attention kernel for this head dim, K/V and
    output dtype, and page size on ``device``'s GPU. The probe asks for a causal configuration;
    the full-attention kernels come from the same kernel sets."""
    with torch.cuda.device(device):
        # The lookup loads kernels through the driver, which needs a current context.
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

    # Maximum unpinned (non-captured) metadata entries retained per component state.
    _MAX_METADATA_CACHE_ENTRIES: ClassVar[int] = 64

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

    def _evict_uncaptured_metadata(self) -> None:
        captured_keys = self._metadata_state.get("_captured_metadata_cache_keys") or ()
        evict_lru_unpinned(self._metadata_cache, self._MAX_METADATA_CACHE_ENTRIES, captured_keys)

    def has_prepared_shape(self, batch_size: int, seq_len: int) -> bool:
        """Check whether the current cache has prepared metadata for a uniform shape.

        Args:
            batch_size: Number of sequences.
            seq_len: Length of each sequence after Ulysses exchange.

        Returns:
            Whether the metadata is present and prepared.
        """
        cached = self._metadata_cache.get((batch_size, (seq_len,) * batch_size))
        return cached is not None and cached["prepared"]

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

        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if capturing:
            captured_keys = self._metadata_state.setdefault("_captured_metadata_cache_keys", set())
            captured_keys.add(cache_key)
        cached = self._metadata_cache.get(cache_key)
        if cached is None:
            self._create_metadata(batch_size, max_seq_len)
            cached = {
                "metadata": self._metadata,
                "prepared": False,
                "seq_lens": None,
            }
            self._metadata_cache[cache_key] = cached
            self._evict_uncaptured_metadata()
        else:
            # Refresh LRU order so active shapes stay resident.
            self._metadata_cache[cache_key] = self._metadata_cache.pop(cache_key)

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
    - Attention over a ``PagedRolloutKVCache``: the TRTLLM attention op reads the cache, given
      the queries only
    """

    # Dense FP8 path of the layer; ``__init__`` sets it for per-tensor FP8 layers on SM107.
    _dense_fp8: Optional[DenseFp8Attention] = None
    _dense_fp8_prequantized: bool = False
    _dense_fp8_fp8_output: bool = False

    # Per-device capacity buckets, shared by all layers. Allocations never grow or retire:
    # captured graphs keep their addresses. Geometric capacities bound retained storage to
    # less than twice the largest allocation.
    _paged_kv_workspaces: ClassVar[dict[torch.device, dict[int, torch.Tensor]]] = {}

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
        self._dtype = dtype
        self._head_group_backends: dict[int, TrtllmAttention] = {}
        self._paged_kv_host_cache: OrderedDict[
            tuple[int, int, int, int], dict[str, torch.Tensor]
        ] = OrderedDict()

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
            seq_len: Sequence length for Q
            attention_mask: Attention mask type
            seq_len_kv: Sequence length for K/V (for cross-attention, defaults to seq_len)
            sparse_backend_args: Module-predicted sparse inputs handed to the core
                prediction hooks. A ``block_sparse_inputs`` payload selects the
                generic block-sparse FMHA.
            timestep: Denoising timestep consumed by the sparse prediction hooks.
            kv: A ``ForwardPlan`` from a ``PagedRolloutKVCache``. When given,
                ``k``/``v`` (or the K/V heads of a fused ``q``) are the new tokens only:
                they are written at ``staging_offset`` and attention runs over everything
                cached before them plus themselves, full within a causal block and causal
                across causal blocks. The first ``kv.num_tokens`` rows are real; rows past
                them are padding, neither written to the cache nor attended, and their
                output rows are zero. ``batch_size`` must be 1.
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
            if batch_size != 1:
                raise ValueError("K/V cache attention takes one video: batch_size must be 1.")
            if k is None and v is None:
                # Fused QKV ``[1, S, H + 2 * H_kv, D]``: take Q, K and V as views, no copy.
                expected_heads = self.num_heads + 2 * self.num_kv_heads
                if q.dim() != 4 or q.shape[2] != expected_heads:
                    raise ValueError(
                        f"K/V cache attention expects fused qkv [1, S, {expected_heads}, D], "
                        f"got {tuple(q.shape)}."
                    )
                kv_heads = self.num_kv_heads
                k = q[:, :, self.num_heads : self.num_heads + kv_heads]
                v = q[:, :, self.num_heads + kv_heads :]
                q = q[:, :, : self.num_heads]
            elif k is None or v is None:
                raise ValueError("K/V cache attention needs separate q, k, v, or one fused qkv.")
            output = forward_over_paged_rollout(self, self.layer_idx, q, k, v, kv, attention_mask)
            return output.view(batch_size, seq_len, -1)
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
        output: torch.Tensor = super().forward(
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

    def prepare_head_groups(
        self, groups: tuple[int, ...], batch_size: int, seq_len: int, *, capturing: bool
    ) -> None:
        """Prepare dense BF16 groups or a whole-group per-tensor FP8 call before CE.

        Args:
            groups: Local head count of each group; together they cover this rank's heads.
            batch_size: Batch size of the gathered Q/K/V.
            seq_len: Global sequence length after the Ulysses exchange.
            capturing: Whether the current stream is capturing a CUDA graph.

        Raises:
            ValueError: The attention recipe or FP8 group widths are unsupported.
            RuntimeError: A group backend or its metadata was not prepared before capture.
        """
        fp8 = is_per_tensor_fp8(self.quant_attention_config)
        if self.sparse_params is not None or (self.quant_attention_config is not None and not fp8):
            raise ValueError("TRTLLM CE requires dense BF16 or per-tensor FP8 attention")
        if fp8 and groups != (self.num_heads,):
            raise ValueError("TRTLLM per-tensor FP8 requires one whole head group")
        for width in dict.fromkeys(groups):
            backend = self if width == self.num_heads else self._head_group_backends.get(width)
            if backend is None:
                if capturing:
                    raise RuntimeError(
                        "TRTLLM head-group backend was not warmed before graph capture"
                    )
                backend = TrtllmAttention(
                    layer_idx=self.layer_idx,
                    num_heads=width,
                    num_kv_heads=width,
                    head_dim=self.head_dim,
                    quant_config=self.quant_config,
                    dtype=self._dtype,
                    attention_metadata_state=self.metadata._metadata_state,
                )
                self._head_group_backends[width] = backend
            if not backend.metadata.has_prepared_shape(batch_size, seq_len):
                if capturing:
                    raise RuntimeError(
                        "TRTLLM head-group metadata was not warmed before graph capture"
                    )
                # Metadata entries may be evicted between eager CE calls. Prepare
                # a missing entry before acquisition, not after CE has begun.
                backend._prepare_metadata(batch_size, seq_len)

    def forward_head_group(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """Run dense attention for a head width prepared by ``prepare_head_groups``.

        Args:
            q: BF16 queries with shape ``[B, S, width, D]``.
            k: BF16 keys with the same shape as ``q``.
            v: BF16 values with the same shape as ``q``.
            **kwargs: Additional arguments forwarded to the attention backend.

        Returns:
            Attention output with the same shape as ``q``.

        Raises:
            KeyError: The group width was not prepared before this call.
        """
        width = q.shape[2]
        backend = self if width == self.num_heads else self._head_group_backends[width]
        return backend.forward(q, k, v, **kwargs).reshape(q.shape)

    def accepts_fp8_qkv(self, fp8_output: bool = False) -> bool:
        """Whether the dense FP8 kernels take prequantized Q/K/V (and write e4m3 output)."""
        return self._dense_fp8_fp8_output if fp8_output else self._dense_fp8_prequantized

    def forward_fp8(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v_descale: torch.Tensor,
        batch_size: int,
        seq_len: int,
        out_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """[B, S, H, D] e4m3 Q/K/V to [B, S, H, D] BF16, or e4m3 when ``out_scale`` is given."""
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
        """Whether ``forward`` accepts a ``kv`` plan.

        The cache path calls the TRTLLM attention op with the queries only, so the op attends to
        K/V already in the cache and does not write to it; the shared helper stages the new
        tokens. It does not combine with quantized or sparse attention.
        """
        return self.quant_attention_config is None and self.sparse_params is None

    def support_kv_cache_page_size(
        self, tokens_per_page: int, dtype: Optional[torch.dtype] = None
    ) -> bool:
        """Whether this build has a fused paged context attention kernel for this head dim,
        page size and bf16 or fp16 K/V on the current GPU. Without one, the op would fall back
        to an unfused path that cannot read the cache."""
        dtype = dtype or self._dtype
        if dtype is None:
            raise ValueError("dtype must be specified for paged K/V cache kernel selection.")
        return (
            self.support_kv_cache()
            and dtype in (torch.bfloat16, torch.float16)
            and _paged_context_kernel_exists(
                self.head_dim, dtype, tokens_per_page, torch.cuda.current_device()
            )
        )

    _PAGED_KV_HOST_CACHE_LIMIT: ClassVar[int] = 32

    def _paged_kv_host_tensors(
        self, kv_pool: torch.Tensor, batch_size: int, seq_len: int, max_kv_len: int
    ) -> dict[str, torch.Tensor]:
        """Host-side inputs of the op for one layer's pool and one causal block geometry. They
        are reused through a bounded LRU cache, including while capturing CUDA graphs."""
        key = (kv_pool.data_ptr(), batch_size, seq_len, max_kv_len)
        tensors = self._paged_kv_host_cache.get(key)
        if tensors is None:
            lengths = partial(torch.full, (batch_size,), dtype=torch.int32)
            tensors = {
                # The op addresses a layer's pages from its pool's base pointer. Each layer's
                # pool is presented as a one-layer pool of its own: pool 0, layer 0 within it.
                "host_kv_cache_pool_pointers": torch.tensor(
                    [[kv_pool.data_ptr(), 0]], dtype=torch.int64
                ),
                "host_kv_cache_pool_mapping": torch.zeros((1, 2), dtype=torch.int32),
                # Upper bounds: the actual key counts are on the device (seq_lens_kv).
                "host_past_key_value_lengths": lengths(max_kv_len),
                "host_context_lengths": lengths(seq_len),
                "host_total_kv_lens": torch.tensor([batch_size * max_kv_len, 0], dtype=torch.int32),
                "host_request_types": lengths(0),
            }
            self._paged_kv_host_cache[key] = tensors
            if len(self._paged_kv_host_cache) > self._PAGED_KV_HOST_CACHE_LIMIT:
                self._paged_kv_host_cache.popitem(last=False)
        else:
            self._paged_kv_host_cache.move_to_end(key)
        return tensors

    def forward_paged_kv(
        self, q: torch.Tensor, kv_pool: torch.Tensor, tables: PagedKVTables
    ) -> torch.Tensor:
        """See ``AttentionBackend.forward_paged_kv``."""
        if not self.support_kv_cache():
            raise NotImplementedError(
                "K/V cache attention does not combine with quantized or sparse attention."
            )
        batch, seq_len, num_heads, head_dim = q.shape
        page_size = kv_pool.shape[3]
        max_kv_len = tables.kv_block_offsets.shape[-1] * page_size
        num_tokens = batch * seq_len
        # Queries only: with no K/V in the input, the op reads K/V from the cache and leaves it
        # as it is.
        q = q.reshape(num_tokens, num_heads * head_dim).contiguous()
        out = torch.empty_like(q)
        host = self._paged_kv_host_tensors(kv_pool, batch, seq_len, max_kv_len)
        rope = self.rope_params
        # Include the native op's reserved workspace so it never resizes captured storage.
        required_bytes = thop.get_trtllm_gen_context_workspace_layout(
            q.dtype,
            batch,
            num_tokens,
            num_heads,
            head_dim,
            rope.dim,
            separate_q_kv_input=True,
            fp8_context_fmha=False,
            skip_fmha_workspace=False,
        )["total_size"]
        workspaces = self._paged_kv_workspaces.setdefault(q.device, {})
        workspace = next(
            (buf for size, buf in sorted(workspaces.items()) if size >= required_bytes), None
        )
        if workspace is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Paged K/V attention workspace first needed during CUDA graph capture; run the "
                    "forward eagerly once before capturing."
                )
            capacity = 1 << (required_bytes - 1).bit_length()
            workspace = workspaces[capacity] = torch.empty(
                capacity, dtype=torch.int8, device=q.device
            )
        FallbackFmha.attention(
            q=q,
            k=None,
            v=None,
            output=out,
            output_sf=None,
            workspace=workspace,
            # Per causal block: its key count (the cached keys it sees plus its own tokens) and
            # its query count.
            sequence_length=tables.seq_lens_kv,
            context_lengths=tables.seq_lens_q,
            # The op's view of the pool: K/V page ids per causal block, for pool 0.
            kv_cache_block_offsets=tables.kv_block_offsets.unsqueeze(0),
            **host,
            max_context_q_len_override=None,
            cache_indirection=None,
            kv_scale_orig_quant=None,
            kv_scale_quant_orig=None,
            out_scale=None,
            rotary_inv_freq=self.rotary_inv_freq,
            rotary_cos_sin=self.rotary_cos_sin,
            latent_cache=None,
            q_pe=None,
            block_ids_per_seq=None,
            attention_sinks=None,
            is_fused_qkv=False,
            update_kv_cache=False,
            predicted_tokens_per_seq=1,
            local_layer_idx=0,
            num_heads=num_heads,
            num_kv_heads=kv_pool.shape[2],
            head_size=head_dim,
            tokens_per_block=page_size,
            max_num_requests=batch,
            max_context_length=seq_len,
            max_seq_len=max_kv_len,
            # No cyclic window: every key a causal block lists is attended.
            attention_window_size=max_kv_len,
            beam_width=1,
            # Full attention within a causal block; the page lists make it causal across them.
            mask_type=int(AttentionMaskType.padding),
            quant_mode=0,
            q_scaling=self.q_scaling,
            position_embedding_type=int(self.position_embedding_type),
            rope_dim=rope.dim,
            rope_base=rope.theta,
            rope_scale_type=int(rope.scale_type),
            rope_scale=rope.scale,
            rope_short_m_scale=rope.short_m_scale,
            rope_long_m_scale=rope.long_m_scale,
            rope_max_positions=rope.max_positions,
            rope_original_max_positions=rope.original_max_positions,
            use_paged_context_fmha=True,
            attention_input_type=int(AttentionInputType.context_only),
            is_mla_enable=False,
            chunked_prefill_buffer_batch_size=None,
            q_lora_rank=None,
            kv_lora_rank=None,
            qk_nope_head_dim=None,
            qk_rope_head_dim=None,
            v_head_dim=None,
            rope_append=None,
            mrope_rotary_cos_sin=None,
            mrope_position_deltas=None,
            helix_position_offsets=None,
            helix_is_inactive_rank=None,
            attention_chunk_size=None,
            softmax_stats_tensor=None,
            is_spec_decoding_enabled=False,
            use_spec_decoding=False,
            is_spec_dec_tree=False,
            spec_decoding_generation_lengths=None,
            spec_decoding_position_offsets=None,
            spec_decoding_packed_mask=None,
            spec_decoding_bl_tree_mask_offset=None,
            spec_decoding_bl_tree_mask=None,
            spec_bl_tree_first_sparse_mask_offset_kv=None,
            sparse_kv_indices=None,
            sparse_kv_offsets=None,
            sparse_attn_indices=None,
            sparse_attn_offsets=None,
            sparse_attn_indices_block_size=1,
            num_contexts=batch,
            num_ctx_tokens=num_tokens,
            max_num_sequences=batch,
        )
        return out.view(batch, seq_len, num_heads, head_dim)
