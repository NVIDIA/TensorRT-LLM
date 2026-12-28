# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Flattened Modeling V2 target pipeline for MiniMax-H3 BF16 on 8x SM100 (Ulysses=8, graph-off)."""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ContextDecorator as _ContextDecorator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional

import torch
import torch.distributed as dist
from diffusers import MiniMaxH3Scheduler
from PIL import Image

from tensorrt_llm._torch.visual_gen.checkpoints import WeightLoader
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from ..ops.sdpa import cleanup_flashinfer_cute_sdpa_caches
from ..ops.vsa import build_h3_vsa_metadata
from ..packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_FPS,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    MINIMAX_H3_TEXT_TAG,
    audio_latent_num_frames,
    build_packed_sequence,
    build_row_timestep_plan_with_schedule_key,
    patchify_video_latents,
    video_latent_num_frames,
)
from ..pipeline import H3PipelineBase, _check_denoise_step, _component_skipped
from ..target_utils import (
    broadcast_tensor_from_rank0,
    coordinate_text_encoder_errors,
    normalize_bf16_sm100_config,
    setup_text_encoder_tp_group,
)
from .components.dense_attention import PADDED_ATTENTION, pre_refiner_opt_enabled
from .components.linear import TensorParallelSubgroup
from .components.tiled_vae import TiledAutoencoderKLMiniMaxH3
from .components.transformer import (
    MiniMaxH3Transformer3DModel,
    takes_key_padding_mask,
    trunk_attention_for,
)
from .components.vae import (
    _prepare_audio_vae_decoder,
    _prepare_vae_decoder,
    cleanup_audio_vae_graphs,
    cleanup_vae_caches,
    decode_audio,
    decode_video,
    defer_audio_vae_clone,
    ensure_audio_vae_graph_captured,
)
from .kernels.dit_attn_ce_scatter import cleanup_ce_scatter_states
from .kernels.fmha_delegation import fmha_delegation_request_scope
from .kernels.interstep_scheduler_triton import (
    H3InterstepSchedule,
    build_interstep_schedule,
    fused_interstep_scheduler_step,
    schedule_matches_scheduler,
)
from .kernels.r5_bookend_ops import (
    PinnedLayoutStager,
    PreSubstageTracer,
    prewarm_r5_pre_pools,
    r5_pre_opt_enabled,
    r5_pre_pinned_layout_enabled,
    r5_pre_pool_prewarm_enabled,
    r5_pre_post_warmup_pool_refresh_enabled,
    r5_pre_scratch_reserve_sizes,
    r5_pre_trace_enabled,
)
from .ops.dit_attn_cute import cleanup_dit_attn_cute_caches
from .ops.graph_off_policy import compile_graph_off, graph_off_execution_context
from .ops.linear import register_h3_to_out_tunable_tactic
from .ops.target_policy import target_policy_context
from .ops.ulysses_qkv import cleanup_ulysses_p2p_workspaces
from .policy import TARGET_POLICY

if TYPE_CHECKING:
    from .text_encoder_tp import MiniMaxH3TensorParallelTextEncoder


class _NvtxRange(_ContextDecorator):
    """Local NVTX range helper."""

    def __init__(
        self, message: str, color: Optional[str] = None, category: Optional[str] = None
    ) -> None:
        del color, category
        self._message = message

    def __enter__(self) -> None:
        torch.cuda.nvtx.range_push(self._message)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        torch.cuda.nvtx.range_pop()
        return False


def nvtx_range(
    message: str, color: Optional[str] = None, category: Optional[str] = None
) -> _NvtxRange:
    return _NvtxRange(message, color=color, category=category)


@dataclass
class _FusedInterstepState:
    """Per-request state bridging ``forward_fn`` and fused ``_scheduler_step``."""

    video_schedule: H3InterstepSchedule
    audio_schedule: H3InterstepSchedule
    step_flags: torch.Tensor
    pending_step_index: Optional[int] = None
    next_step_index: int = 0
    steps_recorded: int = 0


def _validate_step_check_results(
    step_indices: Iterable[int],
    check_results: list[list[int]],
) -> None:
    """Validate reduced ``[v_not_fin, a_not_fin, v_nz, a_nz]`` step flags."""
    for step_idx, (v_nf, a_nf, v_nz, a_nz) in zip(step_indices, check_results, strict=True):
        if v_nf:
            raise RuntimeError(
                f"MiniMax-H3 video velocity is not finite at denoising step {step_idx}; "
                "refusing to emit a corrupt result."
            )
        if not v_nz:
            raise RuntimeError(
                f"MiniMax-H3 video velocity is all zeros at denoising step {step_idx}; "
                "this decodes to a blank output, so the result is rejected."
            )
        if a_nf:
            raise RuntimeError(
                f"MiniMax-H3 audio velocity is not finite at denoising step {step_idx}; "
                "refusing to emit a corrupt result."
            )
        if not a_nz:
            raise RuntimeError(
                f"MiniMax-H3 audio velocity is all zeros at denoising step {step_idx}; "
                "this decodes to a blank output, so the result is rejected."
            )


def _env_disabled(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _pre_te_warmup_enabled() -> bool:
    return pre_refiner_opt_enabled() and not _env_disabled("H3_DISABLE_PRE_TE_WARMUP")


def _pre_te_broadcast_opt_enabled() -> bool:
    return pre_refiner_opt_enabled() and not _env_disabled("H3_DISABLE_PRE_TE_BROADCAST_OPT")


def _pre_scratch_reserve_enabled() -> bool:
    """Return True when untimed startup warmup should pre-populate CUDACachingAllocator pools.

    Eliminates first-long-prompt ``cudaMalloc`` stalls observed on ``p0`` (e.g., 3.03 ms + 6.98 ms
    = 10.01 ms inside TokenRefiner Block 0/1 QK-Norm when prompt token count exceeds warmup).
    Opt out via ``H3_R4_PRE_SCRATCH_RESERVE=0``.
    """
    return pre_refiner_opt_enabled() and _env_bool("H3_R4_PRE_SCRATCH_RESERVE", True)


def _pre_scratch_reserve_sizes() -> tuple[int, ...]:
    """Return simultaneous byte allocations covering both small (<=1 MiB) and large (>1 MiB) pools.

    Held simultaneously in one list and immediately released so PyTorch's ``CUDACachingAllocator``
    retains warm free segments in both its small pool (2 MiB segments) and large pool (20 MiB
    segments) with zero persistent VRAM footprint during inference.
    """
    if r5_pre_pool_prewarm_enabled():
        return r5_pre_scratch_reserve_sizes()
    kib = 1024
    mib = 1024 * 1024
    return (
        # Small-pool allocations (<= 1 MiB): covers TokenRefiner QK-Norm/RoPE/tag temporaries.
        256 * kib,
        256 * kib,
        256 * kib,
        256 * kib,
        512 * kib,
        512 * kib,
        512 * kib,
        512 * kib,
        1 * mib,
        1 * mib,
        1 * mib,
        1 * mib,
        # Large-pool allocations (> 1 MiB): covers TokenRefiner QKV/FFN + packed DiT scratch up to 512 text tokens.
        2 * mib,
        4 * mib,
        8 * mib,
        16 * mib,
        32 * mib,
        64 * mib,
    )


def _reserve_pre_denoise_scratch_pool(device: torch.device) -> int:
    """Pre-warm PyTorch's CUDACachingAllocator small & large pools during untimed startup warmup.

    Returns total bytes touched (0 on CPU or when disabled). All temporary tensors are released
    before returning so steady-state VRAM usage is strictly unchanged.
    """
    if device.type != "cuda" or not torch.cuda.is_available() or not _pre_scratch_reserve_enabled():
        return 0
    if r5_pre_pool_prewarm_enabled():
        stats = prewarm_r5_pre_pools(device)
        return int(stats.get("cuda_bytes", 0))
    sizes = _pre_scratch_reserve_sizes()
    holders: list[torch.Tensor] = []
    total_bytes = 0
    try:
        with torch.cuda.device(device):
            for nbytes in sizes:
                holders.append(torch.empty((nbytes,), dtype=torch.uint8, device=device))
                total_bytes += nbytes
            del holders
            torch.cuda.synchronize(device)
    except Exception as exc:  # noqa: BLE001
        logger.warning("MiniMax-H3 warmup scratch pool pre-reservation skipped: %s", exc)
        return 0
    return total_bytes


_TARGET_CAPABILITY = (10, 0)
_TARGET_WORLD_SIZE = 8
_TARGET_ULYSSES_SIZE = 8
_TARGET_PARALLEL_VAE_SIZE = 8
_TARGET_TEXT_ENCODER_TP_SIZE = 4
_ALLOWED_BF16_DTYPE_STRS = frozenset({"bfloat16", "bf16", "torch.bfloat16"})


def _get_primary_pretrained_config(config: DiffusionPipelineConfig) -> Any:
    model_configs = getattr(config, "model_configs", None)
    if isinstance(model_configs, dict):
        transformer_cfg = model_configs.get("transformer")
        if transformer_cfg is not None:
            return getattr(transformer_cfg, "pretrained_config", None)
    try:
        return getattr(config, "primary_pretrained_config", None)
    except KeyError:
        return None


def _is_bf16_or_unspecified(dtype_val: Any) -> bool:
    if dtype_val is None:
        return True
    if dtype_val is torch.bfloat16:
        return True
    if isinstance(dtype_val, str):
        return dtype_val.strip().lower() in _ALLOWED_BF16_DTYPE_STRS
    return str(dtype_val).strip().lower() in _ALLOWED_BF16_DTYPE_STRS


def _extract_quant_algo(quant_obj: Any) -> Any:
    if quant_obj is None:
        return None
    if isinstance(quant_obj, dict):
        return quant_obj.get("quant_algo")
    return getattr(quant_obj, "quant_algo", None)


def _is_unquantized_bf16(config: DiffusionPipelineConfig) -> bool:
    for attr in ("torch_dtype", "dtype"):
        if not _is_bf16_or_unspecified(getattr(config, attr, None)):
            return False
    if _extract_quant_algo(getattr(config, "quant_config", None)) is not None:
        return False
    if getattr(config, "quant_config_dict", None):
        return False
    if getattr(config, "dynamic_weight_quant", False) or getattr(
        config, "force_dynamic_quantization", False
    ):
        return False
    if _extract_quant_algo(getattr(config, "vae_conv_quant_config", None)) is not None:
        return False
    if getattr(config, "vae_conv_dynamic_weight_quant", False) or getattr(
        config, "vae_conv_dynamic_activation_quant", False
    ):
        return False
    primary = _get_primary_pretrained_config(config)
    if primary is not None:
        for attr in ("torch_dtype", "dtype"):
            if not _is_bf16_or_unspecified(getattr(primary, attr, None)):
                return False
        ckpt_quant = getattr(primary, "quantization_config", None)
        if _extract_quant_algo(ckpt_quant) is not None:
            return False
    return True


def _is_dense_flashinfer_attention(config: DiffusionPipelineConfig) -> bool:
    attn = getattr(config, "attention", None)
    if attn is None:
        return False
    if getattr(attn, "sparse_attention_config", None) is not None:
        return False
    if getattr(attn, "quant_attention_config", None) is not None:
        return False
    if getattr(attn, "quant_config", None) is not None:
        return False
    raw_backend = getattr(attn, "backend", None)
    backend = str(getattr(raw_backend, "value", raw_backend) or "").upper()
    return backend == "CUTEDSL"


def _matches_u8_topology(config: DiffusionPipelineConfig) -> bool:
    """Rank-invariant check of the 8-GPU Ulysses-8 / VAE-8 / TE-TP4 layout."""
    parallel = getattr(config, "parallel", None)
    if parallel is None:
        return False
    attn2d = tuple(getattr(parallel, "attn2d_size", (1, 1)) or (1, 1))
    if (
        getattr(parallel, "parallel_vae_size", 1) != _TARGET_PARALLEL_VAE_SIZE
        or getattr(parallel, "parallel_vae_split_dim", "width") != "width"
        or getattr(parallel, "text_encoder_tp_size", 1) != _TARGET_TEXT_ENCODER_TP_SIZE
        or getattr(parallel, "async_ulysses", False)
        or getattr(parallel, "ulysses_head_plan", None) is not None
        or getattr(parallel, "tp_layout", None) == "token_sharded"
        or attn2d != (1, 1)
    ):
        return False

    vgm = getattr(config, "visual_gen_mapping", None)
    if vgm is not None:
        world_size = getattr(vgm, "world_size", 1)
        ulysses_size = getattr(vgm, "ulysses_size", 1)
        tp_size = getattr(vgm, "tp_size", 1)
        ring_size = getattr(vgm, "ring_size", 1)
        cfg_size = getattr(vgm, "cfg_size", 1)
    else:
        ulysses_size = getattr(parallel, "ulysses_size", 1)
        tp_size = getattr(parallel, "tp_size", 1)
        ring_size = getattr(parallel, "ring_size", 1)
        cfg_size = getattr(parallel, "cfg_size", 1)
        world_size = ulysses_size * tp_size * ring_size * cfg_size

    return (
        world_size == _TARGET_WORLD_SIZE
        and ulysses_size == _TARGET_ULYSSES_SIZE
        and tp_size == 1
        and ring_size == 1
        and cfg_size == 1
    )


def _parse_cuda_ordinal(device_spec: Any) -> int | None:
    if isinstance(device_spec, torch.device):
        if device_spec.type != "cuda":
            return -1
        return device_spec.index
    raw = str(device_spec or "cuda").strip().lower()
    if raw == "cuda":
        return None
    if raw.startswith("cuda:"):
        idx_str = raw.split(":", 1)[1].strip()
        if idx_str.isdigit():
            return int(idx_str)
        return -1
    return -1


def _resolve_assigned_cuda_ordinal(config: DiffusionPipelineConfig) -> int | None:
    """Resolve the single CUDA device ordinal assigned to this rank, ignoring unrelated visible GPUs."""
    device_raw = getattr(config, "device", "cuda") or "cuda"
    device_str = str(device_raw).strip().lower()
    if not device_str.startswith("cuda"):
        return None
    if not torch.cuda.is_available():
        return None
    dev_count = int(torch.cuda.device_count())
    if dev_count <= 0:
        return None
    ordinal = _parse_cuda_ordinal(device_raw)
    if ordinal is None:
        ordinal = int(torch.cuda.current_device())
    if ordinal < 0 or ordinal >= dev_count:
        return None
    return ordinal


def _is_sm100_cuda_device(config: DiffusionPipelineConfig) -> bool:
    """Validate SM100 capability strictly on this rank's assigned CUDA device."""
    ordinal = _resolve_assigned_cuda_ordinal(config)
    if ordinal is None:
        return False
    return tuple(torch.cuda.get_device_capability(ordinal)) == _TARGET_CAPABILITY


def _assigned_sm_count(config: DiffusionPipelineConfig) -> int:
    ordinal = _resolve_assigned_cuda_ordinal(config)
    if ordinal is None:
        return 0
    try:
        return int(torch.cuda.get_device_properties(ordinal).multi_processor_count)
    except Exception:
        return 0


def _reconcile_unanimous_match(local_ok: bool, config: DiffusionPipelineConfig) -> bool:
    """Require an initialized 8-rank process group with unanimous eligibility and uniform SM count."""
    if not (dist.is_available() and dist.is_initialized()):
        return False
    if dist.get_world_size() != _TARGET_WORLD_SIZE:
        return False
    backend = ""
    try:
        backend = str(dist.get_backend() or "").lower()
    except Exception:
        backend = ""
    if backend == "nccl" and torch.cuda.is_available():
        ordinal = _resolve_assigned_cuda_ordinal(config)
        sync_dev = torch.device(f"cuda:{ordinal}") if ordinal is not None else torch.device("cuda")
    else:
        sync_dev = torch.device("cpu")
    sm_cnt = _assigned_sm_count(config) if local_ok else 0
    # Reconcile [all_ok, min_sm, -max_sm] in one MIN all_reduce -> uniform SM count iff min_sm == max_sm > 0!
    flag = torch.tensor(
        [1 if (local_ok and sm_cnt > 0) else 0, sm_cnt, -sm_cnt], dtype=torch.int32, device=sync_dev
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    vals = flag.tolist()
    return bool(int(vals[0]) == 1 and int(vals[1]) > 0 and int(vals[1]) == -int(vals[2]))


def matches_u8_config(config: DiffusionPipelineConfig) -> bool:
    """Pure-config eligibility check for the 8-GPU SM100 BF16 Ulysses-8 graph-off target."""
    primary = _get_primary_pretrained_config(config)
    if primary is not None and getattr(primary, "_fasth3_manifest", None):
        return False
    if getattr(config, "cache", None) is not None:
        return False
    if getattr(config, "runtime_lora", None) is not None:
        return False
    extra_attrs = getattr(config, "extra_attrs", None) or {}
    if isinstance(extra_attrs, dict):
        if extra_attrs.get("workflow", "fl2va") == "ref2va":
            return False
        if extra_attrs.get("ulysses_peer_write", True) is False:
            return False
    cpu_offload = getattr(config, "cpu_offload_config", None)
    if cpu_offload is not None and getattr(cpu_offload, "enable", False):
        return False
    if not _is_unquantized_bf16(config):
        return False
    if not _is_dense_flashinfer_attention(config):
        return False
    if not _matches_u8_topology(config):
        return False
    cuda_graph = getattr(config, "cuda_graph", None)
    if cuda_graph is not None and getattr(cuda_graph, "enable", False):
        return False
    tc_cfg = getattr(config, "torch_compile", None)
    if tc_cfg is not None:
        if not getattr(tc_cfg, "enable", True):
            return False
        if bool(getattr(tc_cfg, "enable_fullgraph", False)):
            return False
    return True


def _matches_target_local(config: DiffusionPipelineConfig) -> bool:
    return matches_u8_config(config) and _is_sm100_cuda_device(config)


def matches_target(config: DiffusionPipelineConfig, checkpoint_dir: Optional[str] = None) -> bool:
    """Strict, job-unanimous routing predicate for MiniMax-H3 BF16 SM100 Ulysses-8 graph-off."""
    del checkpoint_dir
    local_ok = _matches_target_local(config)
    return _reconcile_unanimous_match(local_ok, config)


class H3Bf16Sm100U8Pipeline(H3PipelineBase):
    """Deployment target for MiniMax-H3 BF16 dense attention on 8x SM100 (U8, graph-off)."""

    @contextmanager
    def _execution_context(self) -> Iterator[None]:
        """Scope target policy, graph-off compiler settings, and FMHA delegation to target calls."""
        with ExitStack() as stack:
            stack.enter_context(
                target_policy_context(getattr(self, "_target_policy", TARGET_POLICY))
            )
            stack.enter_context(graph_off_execution_context())
            stack.enter_context(fmha_delegation_request_scope())
            yield

    def _configure_target_policy(self, pipeline_config: DiffusionPipelineConfig) -> None:
        self._target_policy = TARGET_POLICY
        if pipeline_config.torch_compile.enable_autotune:
            raise ValueError("Graph-off target requires torch_compile_config.enable_autotune=false")

    @staticmethod
    def _normalize_pipeline_config(
        pipeline_config: DiffusionPipelineConfig,
    ) -> DiffusionPipelineConfig:
        return normalize_bf16_sm100_config(pipeline_config, internal_backend="FLASHINFER")

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        pipeline_config = self._normalize_pipeline_config(pipeline_config)
        self._target_policy = TARGET_POLICY
        self.text_encoder_tp_size = int(
            getattr(getattr(pipeline_config, "parallel", None), "text_encoder_tp_size", 1)
        )
        vgm = getattr(pipeline_config, "visual_gen_mapping", None)
        world_size = vgm.world_size if vgm is not None else pipeline_config.mapping.world_size
        if self.text_encoder_tp_size > world_size:
            raise ValueError(
                f"text_encoder_tp_size ({self.text_encoder_tp_size}) exceeds "
                f"world_size ({world_size})."
            )
        if world_size != 1:
            supports_topology = (
                vgm is not None
                and vgm.cfg_size == 1
                and vgm.cp_size == 1
                and vgm.ring_size == 1
                and vgm.attn2d_row_size == 1
                and vgm.attn2d_col_size == 1
                and vgm.ulysses_size * pipeline_config.mapping.tp_size == world_size
            )
            if not supports_topology:
                raise NotImplementedError(
                    "MiniMax-H3 supports tensor parallelism and Ulysses: "
                    "cfg_size=1, ring_size=1, attn2d_size=(1, 1), and "
                    "tp_size * ulysses_size=world_size."
                )
            assert vgm is not None
            if vgm.ulysses_size > 1 and not takes_key_padding_mask(pipeline_config.attention):
                raise NotImplementedError(f"MiniMax-H3 Ulysses requires {PADDED_ATTENTION}.")
        self._text_encoder_tp_group = setup_text_encoder_tp_group(
            self.text_encoder_tp_size, world_size, pipeline_config.mapping.rank
        )
        self._text_encoder_is_fused = False
        self._text_encoder_checkpoint_dir: str | None = None
        self._r5_meta_dev: torch.Tensor | None = None
        self._r5_meta_host: torch.Tensor | None = None
        self._r5_token_ids_host: torch.Tensor | None = None
        self._r5_layout_stager: PinnedLayoutStager | None = None
        self._rng_executor: Optional[ThreadPoolExecutor] = None
        self._randn_video_buf: Optional[torch.Tensor] = None
        self._randn_audio_buf: Optional[torch.Tensor] = None
        self._randn_transfer_event: Optional[torch.cuda.Event] = None
        self._video_timesteps_cpu: Optional[list[float]] = None
        self._audio_timesteps_cpu: Optional[list[float]] = None
        self._video_interstep_schedule: Optional[H3InterstepSchedule] = None
        self._audio_interstep_schedule: Optional[H3InterstepSchedule] = None
        self._active_interstep_state: Optional[_FusedInterstepState] = None
        self.workflow = pipeline_config.extra_attrs.get("workflow", "fl2va")
        with self._execution_context():
            self._configure_target_policy(pipeline_config)
            super().__init__(pipeline_config)

    @property
    def _uses_tensor_parallel_text_encoder(self) -> bool:
        return self.text_encoder_tp_size > 1

    @property
    def _loads_text_encoder_on_this_rank(self) -> bool:
        return self.rank < self.text_encoder_tp_size

    def _init_transformer(self) -> None:
        config = self.pipeline_config.primary_model_config
        self.transformer = MiniMaxH3Transformer3DModel(
            config, attention_cls=trunk_attention_for(config)
        )

    def _configure_scheduler_shifts(self) -> None:
        if self.scheduler is not None:
            self.scheduler.set_shift(self.VIDEO_SCHEDULER_SHIFT)
        if self.audio_scheduler is not None:
            self.audio_scheduler.set_shift(self.AUDIO_SCHEDULER_SHIFT)

    def load_weights(self, weights: dict) -> None:
        with self._execution_context():
            super().load_weights(weights)

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list[str | PipelineComponent]] = None,
        **kwargs: object,
    ) -> None:
        with self._execution_context():
            skip_list = list(skip_components or [])
            load_vae = not _component_skipped(skip_list, PipelineComponent.VAE)
            super().load_standard_components(
                checkpoint_dir,
                device,
                skip_components=[*skip_list, PipelineComponent.VAE] if load_vae else skip_list,
                **kwargs,
            )
            if load_vae:
                self.vae = TiledAutoencoderKLMiniMaxH3.from_pretrained(
                    checkpoint_dir,
                    subfolder=PipelineComponent.VAE,
                    torch_dtype=torch.float32,
                ).to(device)
                self.vae.eval()

    def post_load_weights(self) -> None:
        with self._execution_context():
            super(H3PipelineBase, self).post_load_weights()
            self._configure_scheduler_shifts()
            if self.vae is not None and self.device.type == "cuda":
                _prepare_vae_decoder(self.vae)
            if self.audio_vae is not None:
                removed = _prepare_audio_vae_decoder(self.audio_vae)
                if removed:
                    logger.info(
                        f"MiniMax-H3 audio VAE: folded {removed} weight_norm modules into static weights"
                    )

    def _release_randn_buffers(self) -> None:
        self._randn_video_buf = None
        self._randn_audio_buf = None
        self._randn_transfer_event = None

    def _get_rng_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_rng_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-rng")
            self._rng_executor = executor
        return executor

    def wake_up(self) -> None:
        with self._execution_context():
            super().wake_up()

    def sleep(self) -> None:
        with self._execution_context():
            if self._sleep_manager is None:
                raise RuntimeError("Pipeline sleep was not enabled during loading")
            self._check_sleep_world_size()
            if self.vae is not None and hasattr(self.vae, "cleanup"):
                self.vae.cleanup()
            if self.audio_vae is not None:
                cleanup_audio_vae_graphs(self.audio_vae)
            if getattr(self, "text_encoder", None) is not None and hasattr(
                self.text_encoder, "cleanup"
            ):
                self.text_encoder.cleanup()
            if getattr(self, "transformer", None) is not None and hasattr(
                self.transformer, "clear_adaln_cache"
            ):
                self.transformer.clear_adaln_cache()
            self._release_randn_buffers()
            super().sleep()

    def cleanup(self) -> None:
        with self._execution_context():
            if self.vae is not None:
                if hasattr(self.vae, "cleanup"):
                    self.vae.cleanup()
                cleanup_vae_caches(self.vae)
            if self.audio_vae is not None:
                cleanup_audio_vae_graphs(self.audio_vae)
                cleanup_vae_caches(self.audio_vae)
            if getattr(self, "text_encoder", None) is not None and hasattr(
                self.text_encoder, "cleanup"
            ):
                self.text_encoder.cleanup()
            if getattr(self, "transformer", None) is not None and hasattr(
                self.transformer, "clear_adaln_cache"
            ):
                self.transformer.clear_adaln_cache()
            self._release_randn_buffers()
            executor = getattr(self, "_rng_executor", None)
            if executor is not None:
                executor.shutdown(wait=True)
                self._rng_executor = None
            cleanup_ulysses_p2p_workspaces()
            cleanup_flashinfer_cute_sdpa_caches()
            cleanup_dit_attn_cute_caches()
            cleanup_ce_scatter_states()
            self._audio_decode_stream = None
            super().cleanup()

    def _load_tensor_parallel_text_encoder(
        self,
        checkpoint_dir: str,
        device: torch.device,
    ) -> "MiniMaxH3TensorParallelTextEncoder":
        from .text_encoder_tp import MiniMaxH3TensorParallelTextEncoder

        if not self._loads_text_encoder_on_this_rank:
            raise RuntimeError(
                "MiniMax-H3 tensor-parallel text encoder is loaded only on "
                f"ranks < {self.text_encoder_tp_size}; rank {self.rank} "
                "must receive broadcast prompt embeddings."
            )
        text_encoder_mapping = TensorParallelSubgroup(
            self.text_encoder_tp_size, self.rank, self._text_encoder_tp_group
        )
        text_encoder = MiniMaxH3TensorParallelTextEncoder.from_pretrained_config(
            checkpoint_dir, text_encoder_mapping, device
        )
        prefetch = self.text_encoder_tp_size == self.world_size
        weights = WeightLoader(components=PipelineComponent.TEXT_ENCODER).load_weights(
            checkpoint_dir, text_encoder_mapping, prefetch=prefetch
        )
        text_encoder.load_weights(weights)
        return text_encoder.eval()

    def _load_text_encoder(self, checkpoint_dir, device, offloaded):
        self._text_encoder_checkpoint_dir = checkpoint_dir
        self._text_encoder_is_fused = False
        if not self._loads_text_encoder_on_this_rank:
            logger.info("MiniMax-H3 rank %d receives prompt embeddings from rank 0", self.rank)
            return None
        if self._uses_tensor_parallel_text_encoder:
            self._text_encoder_is_fused = True
            encoder = self._load_tensor_parallel_text_encoder(checkpoint_dir, device)
            if "text_encoder" in offloaded and hasattr(encoder, "set_cuda_graph_enabled"):
                encoder.set_cuda_graph_enabled(False)
            return encoder
        if device.type == "cuda" and self.workflow != "ref2va" and "text_encoder" not in offloaded:
            logger.info("MiniMax-H3 loading fused 50-layer text-only encoder at tp_size=1")
            self._text_encoder_is_fused = True
            return self._load_tensor_parallel_text_encoder(checkpoint_dir, device)
        return super()._load_text_encoder(checkpoint_dir, device, offloaded)

    @contextmanager
    def _coordinate_text_encoder_errors(self) -> Iterator[None]:
        with coordinate_text_encoder_errors(
            world_size=self.world_size, rank=self.rank, device=self.device
        ):
            yield

    def _broadcast_tensor_from_rank0(
        self,
        tensor: torch.Tensor | None,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return broadcast_tensor_from_rank0(tensor, rank=self.rank, device=self.device, dtype=dtype)

    def _get_r5_meta_buffers(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return reusable (device, pinned-host) 12-int64 metadata tensors for H3_R5_PRE_OPT."""
        if self._r5_meta_dev is None or self._r5_meta_dev.device != self.device:
            self._r5_meta_dev = torch.zeros(12, dtype=torch.int64, device=self.device)
        else:
            self._r5_meta_dev.zero_()
        if self._r5_meta_host is None:
            if self.device.type == "cuda" and torch.cuda.is_available():
                try:
                    self._r5_meta_host = torch.zeros(
                        12, dtype=torch.int64, pin_memory=prefer_pinned()
                    )
                except Exception:
                    self._r5_meta_host = torch.zeros(12, dtype=torch.int64)
            else:
                self._r5_meta_host = torch.zeros(12, dtype=torch.int64)
        else:
            self._r5_meta_host.zero_()
        return self._r5_meta_dev, self._r5_meta_host

    def _stage_layout_tensors(self, layout):
        """Stage packed layout int64 index tensors onto ``self.device`` (single pinned DMA when R5 opt ON)."""
        if r5_pre_pinned_layout_enabled():
            if self._r5_layout_stager is None:
                self._r5_layout_stager = PinnedLayoutStager()
            return self._r5_layout_stager.stage_int64_tensors(
                (
                    layout.position_ids,
                    layout.token_tags,
                    layout.video_indices,
                    layout.audio_indices,
                    layout.text_indices,
                ),
                self.device,
            )
        return (
            layout.position_ids.to(self.device),
            layout.token_tags.to(self.device),
            layout.video_indices.to(self.device),
            layout.audio_indices.to(self.device),
            layout.text_indices.to(self.device),
        )

    def _stage_token_ids(self, token_ids: list[int]) -> torch.Tensor:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return torch.tensor([token_ids], dtype=torch.long, device=self.device)
        seq_len = len(token_ids)
        ring = getattr(self, "_r5_token_ids_ring", None)
        if ring is None:
            ring = [None, None]
            self._r5_token_ids_ring = ring
            self._r5_token_ids_ring_idx = 0
        slot = int(getattr(self, "_r5_token_ids_ring_idx", 0)) % len(ring)
        self._r5_token_ids_ring_idx = (slot + 1) % len(ring)
        buf = ring[slot]
        if buf is None or int(buf.shape[1]) < seq_len:
            capacity = max(512, seq_len)
            try:
                buf = torch.empty((1, capacity), dtype=torch.long, pin_memory=prefer_pinned())
            except Exception:
                return torch.tensor([token_ids], dtype=torch.long, device=self.device)
            ring[slot] = buf
            self._r5_token_ids_host = buf
        host_view = buf[:, :seq_len]
        host_view[0].copy_(torch.tensor(token_ids, dtype=torch.long))
        device_ids = torch.empty((1, seq_len), dtype=torch.long, device=self.device)
        device_ids.copy_(host_view, non_blocking=True)
        return device_ids

    def _encode_prompt_fused_broadcast(
        self,
        prompt: str,
        keyframes: list[Image.Image],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Coordinate TE errors, shapes, and text-only tags in 1 AllReduce + 1 Broadcast."""
        trace_on = r5_pre_trace_enabled()
        t_start = time.perf_counter() if trace_on else 0.0
        use_r5_pre = r5_pre_opt_enabled()
        # Reserve the 12-int64 device error-control buffer BEFORE encoding so error
        # coordination never requires allocation inside the exception handler.
        meta = torch.zeros(12, dtype=torch.int64, device=self.device)
        meta_host: torch.Tensor | None = None
        prompt_embeds: torch.Tensor | None = None
        text_token_tags: torch.Tensor | None = None
        tags_cpu: torch.Tensor | None = None
        local_error: Exception | None = None
        t_after_local = t_start
        if use_r5_pre:
            try:
                meta, meta_host = self._get_r5_meta_buffers()
            except Exception as buf_err:
                logger.warning(
                    "MiniMax-H3 rank %d pinned metadata allocation failed (%s); "
                    "falling back to pageable staging so TP4 collective order stays aligned.",
                    self.rank,
                    buf_err,
                )
                meta.zero_()
                meta_host = None
        try:
            if self._loads_text_encoder_on_this_rank:
                prompt_embeds, text_token_tags = self._encode_prompt_local(prompt, keyframes)
                if trace_on:
                    t_after_local = time.perf_counter()
            if self._loads_text_encoder_on_this_rank and self.rank == 0:
                if prompt_embeds is None or text_token_tags is None:
                    raise ValueError("rank 0 prompt outputs are required for MiniMax-H3 broadcast.")
                prompt_embeds = prompt_embeds.to(device=self.device, dtype=self.dtype).contiguous()
                pe_ndim = int(prompt_embeds.ndim)
                tags_ndim = int(text_token_tags.ndim)
                if 1 <= pe_ndim <= 4 and 1 <= tags_ndim <= 4:
                    tags_cpu = (
                        text_token_tags
                        if text_token_tags.device.type == "cpu"
                        else text_token_tags.cpu()
                    )
                    all_text_tags = (
                        not keyframes
                        and tags_ndim == 1
                        and bool((tags_cpu == MINIMAX_H3_TEXT_TAG).all().item())
                    )
                    meta_cpu = [0] * 12
                    meta_cpu[1] = pe_ndim
                    for idx, dim_size in enumerate(prompt_embeds.shape):
                        meta_cpu[2 + idx] = int(dim_size)
                    meta_cpu[6] = tags_ndim
                    for idx, dim_size in enumerate(text_token_tags.shape):
                        meta_cpu[7 + idx] = int(dim_size)
                    meta_cpu[11] = 1 if all_text_tags else 0
                    if use_r5_pre and meta_host is not None:
                        for idx, val in enumerate(meta_cpu):
                            meta_host[idx] = val
                        meta.copy_(meta_host, non_blocking=(self.device.type == "cuda"))
                    else:
                        meta.copy_(torch.tensor(meta_cpu, dtype=torch.int64))
        except Exception as error:
            local_error = error
            meta.zero_()
            meta[0] = self.rank + 1

        dist.all_reduce(meta, op=dist.ReduceOp.MAX)
        meta_list = meta.tolist()
        failed_rank_id = int(meta_list[0]) - 1
        if failed_rank_id >= 0:
            message = f"MiniMax-H3 text encoding failed on rank {failed_rank_id}"
            if local_error is not None:
                message += f": {local_error}"
            raise RuntimeError(message) from local_error

        pe_ndim = int(meta_list[1])
        if pe_ndim <= 0:
            prompt_embeds = self._broadcast_tensor_from_rank0(prompt_embeds, dtype=self.dtype)
            text_token_tags = self._broadcast_tensor_from_rank0(text_token_tags, dtype=torch.long)
            return prompt_embeds, text_token_tags.cpu()

        pe_shape = tuple(int(v) for v in meta_list[2 : 2 + pe_ndim])
        tags_ndim = int(meta_list[6])
        tags_shape = tuple(int(v) for v in meta_list[7 : 7 + tags_ndim])
        all_text_tags = bool(meta_list[11])

        if self.rank != 0:
            prompt_embeds = torch.empty(pe_shape, dtype=self.dtype, device=self.device)
        assert prompt_embeds is not None
        dist.broadcast(prompt_embeds, src=0)

        if trace_on:
            t_end = time.perf_counter()
            logger.info(
                "H3_R5_PRE_TRACE[rank=%d] encode_prompt_fused_broadcast: local=%.2fms total=%.2fms pe_shape=%s",
                self.rank,
                (t_after_local - t_start) * 1000.0,
                (t_end - t_start) * 1000.0,
                pe_shape,
            )

        if all_text_tags:
            if self.rank == 0 and tags_cpu is not None:
                return prompt_embeds, tags_cpu
            return prompt_embeds, torch.full(tags_shape, MINIMAX_H3_TEXT_TAG, dtype=torch.long)

        if self.rank == 0:
            assert text_token_tags is not None
            tags_dev = text_token_tags.to(device=self.device, dtype=torch.long).contiguous()
        else:
            tags_dev = torch.empty(tags_shape, dtype=torch.long, device=self.device)
        dist.broadcast(tags_dev, src=0)
        return prompt_embeds, (
            tags_cpu if self.rank == 0 and tags_cpu is not None else tags_dev.cpu()
        )

    def _encode_prompt(
        self,
        prompt: str,
        keyframes: list[Image.Image],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._uses_tensor_parallel_text_encoder and keyframes:
            raise NotImplementedError(
                "MiniMax-H3 tensor-parallel text encoder currently supports "
                "text-only prompts; set text_encoder_tp_size=1 for keyframe requests."
            )
        if self.world_size == 1:
            return self._encode_prompt_local(prompt, keyframes)

        if (
            self.text_encoder_tp_size < self.world_size
            and dist.is_initialized()
            and _pre_te_broadcast_opt_enabled()
        ):
            return self._encode_prompt_fused_broadcast(prompt, keyframes)

        prompt_embeds: torch.Tensor | None = None
        text_token_tags: torch.Tensor | None = None
        with self._coordinate_text_encoder_errors():
            if self._loads_text_encoder_on_this_rank:
                prompt_embeds, text_token_tags = self._encode_prompt_local(prompt, keyframes)

        if self.text_encoder_tp_size == self.world_size:
            assert prompt_embeds is not None and text_token_tags is not None
            prompt_embeds = prompt_embeds.to(device=self.device, dtype=self.dtype).contiguous()
            if dist.is_initialized():
                dist.broadcast(prompt_embeds, src=0)
            return prompt_embeds, text_token_tags.cpu()

        prompt_embeds = self._broadcast_tensor_from_rank0(prompt_embeds, dtype=self.dtype)
        text_token_tags = self._broadcast_tensor_from_rank0(text_token_tags, dtype=torch.long)
        return prompt_embeds, text_token_tags.cpu()

    def _encode_text_tokens(
        self, token_ids: list[int], vision_inputs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if self._uses_tensor_parallel_text_encoder:
            input_ids = self._stage_token_ids(token_ids)
            if vision_inputs:
                raise NotImplementedError(
                    "MiniMax-H3 tensor-parallel text encoder currently supports "
                    "text-only prompts; set text_encoder_tp_size=1 for requests "
                    "with Qwen3-VL vision inputs."
                )
            with self.offloader.context_if_requested("text_encoder"):
                return self.text_encoder.encode(input_ids).to(device=self.device, dtype=self.dtype)
        if getattr(self, "_text_encoder_is_fused", False):
            if vision_inputs:
                checkpoint_dir = getattr(self, "_text_encoder_checkpoint_dir", None)
                if checkpoint_dir is None:
                    raise RuntimeError(
                        "MiniMax-H3 fused text encoder cannot fall back to vision inputs "
                        "without a checkpoint directory."
                    )
                self.text_encoder = None
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self.text_encoder = super()._load_text_encoder(
                    checkpoint_dir,
                    self.device,
                    self.offloader.requested_components(),
                )
                self._text_encoder_is_fused = False
                return super()._encode_text_tokens(token_ids, vision_inputs)
            input_ids = self._stage_token_ids(token_ids)
            with self.offloader.context_if_requested("text_encoder"):
                return self.text_encoder.encode(input_ids).to(device=self.device, dtype=self.dtype)
        return super()._encode_text_tokens(token_ids, vision_inputs)

    def _set_timesteps(self, num_inference_steps: int) -> None:
        self.scheduler.set_timesteps(num_inference_steps, device="cpu")
        self.audio_scheduler.set_timesteps(num_inference_steps, device="cpu")
        video_ts_cpu_t = self.scheduler.timesteps
        audio_ts_cpu_t = self.audio_scheduler.timesteps
        video_sigmas_cpu_t = (
            self.scheduler.sigmas
            if hasattr(self.scheduler, "sigmas") and isinstance(self.scheduler.sigmas, torch.Tensor)
            else None
        )
        audio_sigmas_cpu_t = (
            self.audio_scheduler.sigmas
            if hasattr(self.audio_scheduler, "sigmas")
            and isinstance(self.audio_scheduler.sigmas, torch.Tensor)
            else None
        )
        self._video_timesteps_cpu = video_ts_cpu_t.tolist()
        self._audio_timesteps_cpu = audio_ts_cpu_t.tolist()
        if self.device.type != "cpu":
            if video_sigmas_cpu_t is not None:
                self.scheduler.sigmas = video_sigmas_cpu_t.to(self.device)
            self.scheduler.timesteps = video_ts_cpu_t.to(self.device)
            if audio_sigmas_cpu_t is not None:
                self.audio_scheduler.sigmas = audio_sigmas_cpu_t.to(self.device)
            self.audio_scheduler.timesteps = audio_ts_cpu_t.to(self.device)
        self._video_interstep_schedule = build_interstep_schedule(
            self.scheduler,
            timesteps_cpu=video_ts_cpu_t,
            sigmas_cpu=video_sigmas_cpu_t,
        )
        self._audio_interstep_schedule = build_interstep_schedule(
            self.audio_scheduler,
            timesteps_cpu=audio_ts_cpu_t,
            sigmas_cpu=audio_sigmas_cpu_t,
        )

    @nvtx_range("_scheduler_step", color="blue")
    def _scheduler_step(
        self,
        latents,
        extra_stream_latents,
        noise_pred,
        extra_noise_preds,
        timestep,
        scheduler,
        extra_stream_schedulers,
        scheduler_step_kwargs=None,
        extra_stream_timesteps=None,
    ):
        """Fuse video/audio FP32 scheduler update and validity checks into one Triton launch."""
        state = getattr(self, "_active_interstep_state", None)
        if state is not None and state.pending_step_index is not None:
            step_idx = state.pending_step_index
            audio_sched = extra_stream_schedulers.get("audio") if extra_stream_schedulers else None
            audio_lat = extra_stream_latents.get("audio") if extra_stream_latents else None
            audio_noise = extra_noise_preds.get("audio") if extra_noise_preds else None
            can_fuse = (
                not scheduler_step_kwargs
                and scheduler is self.scheduler
                and audio_sched is self.audio_scheduler
                and len(extra_stream_schedulers or {}) == 1
                and len(extra_noise_preds or {}) == 1
                and step_idx == state.next_step_index
                and 0 <= step_idx < state.video_schedule.num_steps
                and latents.device.type == "cuda"
                and latents.dtype == torch.float32
                and noise_pred.dtype == torch.float32
                and audio_lat is not None
                and audio_noise is not None
                and audio_lat.device == latents.device
                and audio_lat.dtype == torch.float32
                and audio_noise.dtype == torch.float32
            )
            if can_fuse:
                t_start = time.time()
                next_video, next_audio = fused_interstep_scheduler_step(
                    latents,
                    noise_pred,
                    state.video_schedule,
                    step_idx,
                    audio_sample=audio_lat,
                    audio_velocity=audio_noise,
                    audio_schedule=state.audio_schedule,
                    step_flags=state.step_flags,
                    inplace=True,
                )
                extra_stream_latents["audio"] = next_audio
                # Keep scheduler._step_index synchronized with stock MiniMaxH3Scheduler.step().
                scheduler._step_index = step_idx + 1
                audio_sched._step_index = step_idx + 1
                state.pending_step_index = None
                state.next_step_index = step_idx + 1
                state.steps_recorded = max(state.steps_recorded, step_idx + 1)
                return next_video, extra_stream_latents, time.time() - t_start

            # Defensive fallback: record validity flags so no check is ever skipped.
            state.pending_step_index = None
            state.next_step_index = step_idx + 1
            state.steps_recorded = max(state.steps_recorded, step_idx + 1)
            if 0 <= step_idx < state.step_flags.shape[0]:
                if noise_pred.numel() > 0:
                    state.step_flags[step_idx, 0] = (~torch.isfinite(noise_pred).all()).to(
                        torch.int32
                    )
                    state.step_flags[step_idx, 2] = noise_pred.any().to(torch.int32)
                if audio_noise is not None and audio_noise.numel() > 0:
                    state.step_flags[step_idx, 1] = (~torch.isfinite(audio_noise).all()).to(
                        torch.int32
                    )
                    state.step_flags[step_idx, 3] = audio_noise.any().to(torch.int32)

        return super()._scheduler_step(
            latents,
            extra_stream_latents,
            noise_pred,
            extra_noise_preds,
            timestep,
            scheduler,
            extra_stream_schedulers,
            scheduler_step_kwargs=scheduler_step_kwargs,
            extra_stream_timesteps=extra_stream_timesteps,
        )

    def _acquire_cpu_randn_buffers(
        self,
        video_shape: tuple[int, ...],
        audio_shape: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Allocate non-inference host buffers so the worker thread can write in-place
        # via out= regardless of thread-local torch.inference_mode() state.
        use_pinned = self.device.type == "cuda" and torch.cuda.is_available()
        with torch.inference_mode(False):
            if use_pinned:
                prev_event = getattr(self, "_randn_transfer_event", None)
                if prev_event is not None:
                    prev_event.synchronize()
                    self._randn_transfer_event = None
                v_buf = getattr(self, "_randn_video_buf", None)
                if v_buf is None or tuple(v_buf.shape) != video_shape or not v_buf.is_pinned():
                    v_buf = torch.empty(
                        video_shape, dtype=torch.float32, pin_memory=prefer_pinned()
                    )
                    self._randn_video_buf = v_buf
                a_buf = getattr(self, "_randn_audio_buf", None)
                if a_buf is None or tuple(a_buf.shape) != audio_shape or not a_buf.is_pinned():
                    a_buf = torch.empty(
                        audio_shape, dtype=torch.float32, pin_memory=prefer_pinned()
                    )
                    self._randn_audio_buf = a_buf
                return v_buf, a_buf
            return (
                torch.empty(video_shape, dtype=torch.float32),
                torch.empty(audio_shape, dtype=torch.float32),
            )

    @staticmethod
    @torch.no_grad()
    def _fill_cpu_latents(
        video_buf: torch.Tensor,
        audio_buf: torch.Tensor,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Bit-exact CPU torch.Generator draw order matching _prepare_latents.
        torch.randn(video_buf.shape, generator=generator, out=video_buf)
        torch.randn(audio_buf.shape, generator=generator, out=audio_buf)
        return video_buf, audio_buf

    def _launch_async_cpu_latents(
        self,
        *,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        generator: torch.Generator,
    ) -> Future[tuple[torch.Tensor, torch.Tensor]]:
        video_shape = (
            1,
            self.vae.config.latent_channels,
            num_latent_frames,
            latent_height,
            latent_width,
        )
        audio_shape = (
            num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS,
            self.audio_vae.config.latent_channels,
        )
        video_buf, audio_buf = self._acquire_cpu_randn_buffers(video_shape, audio_shape)
        return self._get_rng_executor().submit(
            self._fill_cpu_latents, video_buf, audio_buf, generator
        )

    def _finish_async_cpu_latents(
        self,
        future: Future[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_cpu, audio_cpu = future.result()
        non_blocking = self.device.type == "cuda" and video_cpu.is_pinned()
        video_gpu = video_cpu.to(self.device, non_blocking=non_blocking)
        audio_rows = audio_cpu.to(self.device, non_blocking=non_blocking)
        if non_blocking:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self._randn_transfer_event = ev
        video_rows = patchify_video_latents(
            video_gpu,
            self.transformer.config.patch_size,
        )
        return video_rows, audio_rows

    def _decode_video(
        self,
        rows: torch.Tensor,
        num_condition_rows: int,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
    ) -> torch.Tensor:
        return decode_video(
            self.vae,
            self.offloader,
            self.device,
            self.transformer.config.patch_size,
            rows,
            num_condition_rows,
            num_latent_frames,
            latent_height,
            latent_width,
        )

    def _decode_audio(
        self,
        rows: torch.Tensor,
        num_audio_latents: int,
    ) -> torch.Tensor:
        return decode_audio(self.audio_vae, self.offloader, self.device, rows, num_audio_latents)

    def _get_audio_decode_stream(self, device: torch.device | None = None) -> torch.cuda.Stream:
        target_dev = self.device if device is None else device
        stream = getattr(self, "_audio_decode_stream", None)
        if stream is None or stream.device != target_dev:
            stream = torch.cuda.Stream(device=target_dev)
            self._audio_decode_stream = stream
        return stream

    def decode_latents(
        self,
        latents: torch.Tensor,
        decode_fn,
        extra_latents=None,
    ):
        """Overlap Audio VAE decoding cleanly behind Video VAE decoding."""
        with self._execution_context():
            vgm = self.pipeline_config.visual_gen_mapping if self._parallel_vae_enabled else None
            if self._parallel_vae_enabled:
                assert vgm is not None
                decode_ranks = set(vgm.vae_ranks)
            else:
                decode_ranks = {0}

            if self.rank not in decode_ranks:
                n_results = 1 + (len(extra_latents) if extra_latents else 0)
                return (None,) * n_results if n_results > 1 else None

            offloaded = (
                self.offloader.requested_components() if hasattr(self, "offloader") else set()
            )
            can_overlap = (
                extra_latents is not None
                and len(extra_latents) == 1
                and "audio" in extra_latents
                and self.device.type == "cuda"
                and torch.cuda.is_available()
                and "vae" not in offloaded
                and "audio_vae" not in offloaded
            )
            if not can_overlap:
                return super().decode_latents(latents, decode_fn, extra_latents)

            audio_latents, audio_fn = extra_latents["audio"]
            primary_stream = torch.cuda.current_stream(self.device)

            can_asym_audio = (
                self._parallel_vae_enabled
                and vgm is not None
                and vgm.vae_group is not None
                and dist.get_world_size(vgm.vae_group) >= 4
                and self.vae is not None
                and self.audio_vae is not None
                and getattr(self.audio_vae, "hop_length", None) is not None
                and isinstance(audio_latents, torch.Tensor)
                and audio_latents.is_cuda
                and audio_latents.ndim == 2
                and audio_latents.shape[0] % MINIMAX_H3_AUDIO_CHANNELS == 0
            )
            if can_asym_audio:
                assert vgm is not None and vgm.vae_group is not None
                vae_group = vgm.vae_group
                group_rank = dist.get_rank(vae_group)
                audio_owner_group_rank = 0
                audio_src_global_rank = dist.get_global_rank(vae_group, audio_owner_group_rank)
                num_audio_latents = int(audio_latents.shape[0]) // MINIMAX_H3_AUDIO_CHANNELS

                wave_done_event = None
                audio_stream = None
                if group_rank == audio_owner_group_rank:
                    audio_stream = self._get_audio_decode_stream()
                    ensure_audio_vae_graph_captured(
                        self.audio_vae,
                        self.device,
                        audio_latents,
                        num_audio_latents,
                        stream=audio_stream,
                    )
                    wave_done_event = torch.cuda.Event()

                overlap_ctx = (
                    self.vae.audio_overlap_context(audio_owner_group_rank, wave_done_event)
                    if hasattr(self.vae, "audio_overlap_context")
                    else nullcontext(None)
                )
                with overlap_ctx as overlap_state:
                    video_result = decode_fn(latents)
                wave_event_recorded = bool(
                    overlap_state is not None and overlap_state.wave_event_recorded
                )

                pending_tile_calib = bool(
                    hasattr(self.vae, "has_pending_tile_calibration")
                    and self.vae.has_pending_tile_calibration()
                )
                audio_calib_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
                audio_result: torch.Tensor | None = None
                try:
                    if group_rank == audio_owner_group_rank:
                        assert audio_stream is not None and wave_done_event is not None
                        if wave_event_recorded:
                            audio_stream.wait_event(wave_done_event)
                        else:
                            fallback_ready = torch.cuda.Event()
                            fallback_ready.record(primary_stream)
                            audio_stream.wait_event(fallback_ready)
                        audio_latents.record_stream(audio_stream)

                        if pending_tile_calib:
                            ev_aud_start = torch.cuda.Event(enable_timing=True)
                            ev_aud_end = torch.cuda.Event(enable_timing=True)
                            with (
                                defer_audio_vae_clone(self.audio_vae),
                                torch.cuda.stream(audio_stream),
                            ):
                                ev_aud_start.record(audio_stream)
                                audio_raw = audio_fn(audio_latents)
                                ev_aud_end.record(audio_stream)
                            audio_calib_events = (ev_aud_start, ev_aud_end)
                        else:
                            with (
                                defer_audio_vae_clone(self.audio_vae),
                                torch.cuda.stream(audio_stream),
                            ):
                                audio_raw = audio_fn(audio_latents)

                        audio_done = torch.cuda.Event()
                        audio_done.record(audio_stream)
                        if isinstance(audio_raw, torch.Tensor) and audio_raw.is_cuda:
                            audio_raw.record_stream(primary_stream)
                        primary_stream.wait_event(audio_done)
                        audio_result = audio_raw.contiguous().clone()
                    skip_audio_broadcast = bool(
                        hasattr(self.vae, "is_rank0_output_only")
                        and self.vae.is_rank0_output_only()
                        and audio_owner_group_rank == 0
                    )
                    if group_rank != audio_owner_group_rank:
                        if skip_audio_broadcast:
                            audio_result = None
                        else:
                            num_samples = num_audio_latents * int(self.audio_vae.hop_length)
                            audio_result = torch.empty(
                                (1, MINIMAX_H3_AUDIO_CHANNELS, num_samples),
                                dtype=torch.float32,
                                device=self.device,
                            )

                    if not skip_audio_broadcast:
                        assert audio_result is not None
                        dist.broadcast(audio_result, src=audio_src_global_rank, group=vae_group)
                    if pending_tile_calib and hasattr(
                        self.vae, "finalize_pending_tile_calibration"
                    ):
                        self.vae.finalize_pending_tile_calibration(
                            audio_events=audio_calib_events,
                        )
                        if r5_pre_post_warmup_pool_refresh_enabled():
                            prewarm_r5_pre_pools(self.device)
                except Exception:
                    if pending_tile_calib and hasattr(self.vae, "clear_pending_tile_calibration"):
                        self.vae.clear_pending_tile_calibration()
                    raise
                return video_result, audio_result

            audio_stream = self._get_audio_decode_stream()
            denoise_done = torch.cuda.Event()
            denoise_done.record(primary_stream)
            audio_stream.wait_event(denoise_done)
            if isinstance(audio_latents, torch.Tensor) and audio_latents.is_cuda:
                audio_latents.record_stream(audio_stream)

            defer_ctx = (
                defer_audio_vae_clone(self.audio_vae)
                if self.audio_vae is not None
                else nullcontext()
            )
            with defer_ctx, torch.cuda.stream(audio_stream):
                audio_raw = audio_fn(audio_latents)
            audio_done = torch.cuda.Event()
            audio_done.record(audio_stream)
            if isinstance(audio_raw, torch.Tensor) and audio_raw.is_cuda:
                audio_raw.record_stream(primary_stream)

            try:
                video_result = decode_fn(latents)
            finally:
                primary_stream.wait_event(audio_done)
            audio_result = (
                audio_raw.contiguous().clone()
                if isinstance(audio_raw, torch.Tensor) and audio_raw.is_cuda
                else audio_raw
            )
            return video_result, audio_result

    def infer(self, req: Any) -> PipelineOutput:
        with self._execution_context():
            return super().infer(req)

    @torch.inference_mode()
    def forward(
        self,
        *,
        prompt: str,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        num_inference_steps: int,
        keyframes: Optional[list[Image.Image]] = None,
        keyframe_anchors: Optional[tuple[str, ...]] = None,
        references: Optional[list] = None,
        output_type: Literal["pt", "latent"] = "pt",
    ) -> PipelineOutput:
        with self._execution_context():
            manager = getattr(self, "_sleep_manager", None)
            with manager.generation() if manager is not None else nullcontext():
                return self._forward(
                    prompt=prompt,
                    seed=seed,
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    frame_rate=frame_rate,
                    num_inference_steps=num_inference_steps,
                    keyframes=keyframes,
                    keyframe_anchors=keyframe_anchors,
                    references=references,
                    output_type=output_type,
                )

    def _forward(
        self,
        *,
        prompt: str,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        num_inference_steps: int,
        keyframes: Optional[list[Image.Image]] = None,
        keyframe_anchors: Optional[tuple[str, ...]] = None,
        references: Optional[list] = None,
        output_type: Literal["pt", "latent"] = "pt",
    ) -> PipelineOutput:
        pipeline_start = time.time()
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        pre_tracer = PreSubstageTracer(
            enabled=r5_pre_trace_enabled(),
            rank=self.rank,
            sync_cuda=False,
            device=self.device,
        )
        pre_tracer.reset()

        keyframes = keyframes or []
        num_frames = self._validate_request(
            prompt,
            height,
            width,
            num_frames,
            frame_rate,
        )
        attention = self.pipeline_config.primary_model_config.attention
        sparse = getattr(attention, "sparse_attention_config", None)
        vsa = (
            getattr(attention, "backend", "VANILLA") in ("CUTEDSL", "TRTLLM")
            and getattr(sparse, "algorithm", None) == "vsa"
        )
        if vsa and (keyframes or references):
            raise ValueError("MiniMax-H3 VSA currently supports text-to-video only.")
        if keyframe_anchors is None:
            keyframe_anchors = ("first", "last")[: len(keyframes)]
        keyframes = self._prepare_keyframes(
            keyframes,
            keyframe_anchors,
            height,
            width,
        )
        generator = self._request_generator(seed)
        num_latent_frames = video_latent_num_frames(num_frames)
        latent_height = height // self.vae.spatial_compression_ratio
        latent_width = width // self.vae.spatial_compression_ratio
        num_audio_latents = audio_latent_num_frames(num_frames)

        # Overlap bit-exact CPU randn_tensor in a background worker thread behind
        # text_encoder, token_refiner, RoPE, and prepare_adaln_plan on T2VA requests
        # (where generator is untouched before _prepare_latents).
        can_async_latents = (
            not references
            and not keyframes
            and getattr(self, "workflow", "fl2va") != "ref2va"
            and type(self)._prepare_latents is H3PipelineBase._prepare_latents
            and isinstance(generator, torch.Generator)
            and generator.device.type == "cpu"
        )
        latents_future: Optional[Future[tuple[torch.Tensor, torch.Tensor]]] = (
            self._launch_async_cpu_latents(
                num_latent_frames=num_latent_frames,
                latent_height=latent_height,
                latent_width=latent_width,
                num_audio_latents=num_audio_latents,
                generator=generator,
            )
            if can_async_latents
            else None
        )
        try:
            conditioning = self._reference_conditioning(
                references, prompt, height, width, num_frames, keyframes, generator
            )
            if conditioning is None:
                audio_condition_latents = None
                prompt_embeds, text_token_tags = self._encode_prompt(prompt, keyframes)
                layout = build_packed_sequence(
                    text_token_tags,
                    num_latent_frames,
                    latent_height,
                    latent_width,
                    num_audio_latents,
                    self.transformer.config.patch_size,
                    keyframe_anchors,
                )
                condition_latents = self._encode_keyframes(
                    keyframes,
                    latent_height,
                    latent_width,
                    generator,
                )
            else:
                prompt_embeds, layout, condition_latents, audio_condition_latents = conditioning
            pre_tracer.mark("conditioning_te")
            if r5_pre_pinned_layout_enabled() and hasattr(self, "_stage_layout_tensors"):
                position_ids, token_tags, video_indices, audio_indices, text_indices = (
                    self._stage_layout_tensors(layout)
                )
            else:
                position_ids = layout.position_ids.to(self.device)
                token_tags = layout.token_tags.to(self.device)
                video_indices = layout.video_indices.to(self.device)
                audio_indices = layout.audio_indices.to(self.device)
                text_indices = layout.text_indices.to(self.device)
            pre_tracer.mark("layout_h2d")

            self._set_timesteps(num_inference_steps)
            # The denoise loop indexes both schedules with one counter, and
            # set_timesteps collapses float32 duplicates, so unequal lengths would
            # silently truncate a stream instead of failing.
            if len(self.scheduler.timesteps) != len(self.audio_scheduler.timesteps):
                raise RuntimeError(
                    "MiniMax-H3 video and audio schedules disagree: "
                    f"{len(self.scheduler.timesteps)} vs "
                    f"{len(self.audio_scheduler.timesteps)} steps."
                )
            video_ts_cpu = getattr(self, "_video_timesteps_cpu", None)
            audio_ts_cpu = getattr(self, "_audio_timesteps_cpu", None)
            if (
                video_ts_cpu is None
                or audio_ts_cpu is None
                or len(video_ts_cpu) != len(self.scheduler.timesteps)
                or len(audio_ts_cpu) != len(self.audio_scheduler.timesteps)
            ):
                stacked_ts = torch.stack(
                    (self.scheduler.timesteps, self.audio_scheduler.timesteps)
                ).cpu()
                video_ts_cpu = stacked_ts[0].tolist()
                audio_ts_cpu = stacked_ts[1].tolist()
            row_timestep_plan, ts_idx_bounds, adaln_schedule_key = (
                build_row_timestep_plan_with_schedule_key(
                    layout,
                    video_ts_cpu,
                    audio_ts_cpu,
                    condition_video_noise_aug=MINIMAX_H3_KEYFRAME_NOISE_AUG,
                    condition_audio_timestep=1.0,
                    device=self.device,
                )
            )
            pre_tracer.mark("timesteps")
            attach_layout_info = getattr(self.transformer, "attach_layout_info", None)
            adaln_plan = None
            sharded_plan = None
            prepare_adaln_plan = getattr(self.transformer, "prepare_adaln_plan", None)
            prepare_sharded_step_plan = getattr(self.transformer, "prepare_sharded_step_plan", None)
            can_use_sharded_interstep = (
                prepare_sharded_step_plan is not None
                and getattr(getattr(self.transformer, "sharder", None), "size", 1) > 1
                and isinstance(self.scheduler, MiniMaxH3Scheduler)
                and isinstance(self.audio_scheduler, MiniMaxH3Scheduler)
                and not getattr(self, "_transformer_quant_dispatchers", None)
                and not getattr(self, "_cuda_graph_runners", None)
                and not (
                    getattr(self, "cache_accelerator", None) and self.cache_accelerator.is_enabled()
                )
            )
            with self.offloader.context_if_requested("transformer"):
                static_context = self.prepare_transformer_inputs(
                    "prepare_static_context",
                    encoder_hidden_states=prompt_embeds,
                    position_ids=position_ids,
                )
                resolved_static_context = self.resolve_transformer_inputs(static_context)
                pre_tracer.mark("static_context_refiner")
                if attach_layout_info is not None and resolved_static_context is not None:
                    attach_layout_info(
                        resolved_static_context,
                        token_tags=token_tags,
                        video_indices=video_indices,
                        audio_indices=audio_indices,
                        text_indices=text_indices,
                        cpu_token_tags=layout.token_tags,
                        cpu_video_indices=layout.video_indices,
                        cpu_audio_indices=layout.audio_indices,
                        cpu_text_indices=layout.text_indices,
                        num_condition_video_rows=layout.num_condition_video_rows,
                        timestep_plan=row_timestep_plan,
                        cpu_timestep_plan=None,
                        timestep_index_bounds=ts_idx_bounds,
                    )
                pre_tracer.mark("attach_layout")
                if prepare_adaln_plan is not None:
                    unique_ts_list = [unique_timesteps for unique_timesteps, _ in row_timestep_plan]
                    if hasattr(self.transformer, "clear_adaln_cache"):
                        adaln_plan = prepare_adaln_plan(
                            unique_ts_list,
                            schedule_key=adaln_schedule_key,
                        )
                    else:
                        adaln_plan = prepare_adaln_plan(unique_ts_list)
                pre_tracer.mark("adaln_plan")
                condition_rows = layout.num_condition_video_rows
                audio_condition_rows = layout.num_condition_audio_rows
                if (
                    can_use_sharded_interstep
                    and resolved_static_context is not None
                    and condition_rows == 0
                    and audio_condition_rows == 0
                ):
                    sharded_plan = prepare_sharded_step_plan(
                        resolved_static_context,
                        token_tags=token_tags,
                        cpu_video_indices=layout.video_indices,
                        cpu_audio_indices=layout.audio_indices,
                        cpu_text_indices=layout.text_indices,
                        num_condition_video_rows=0,
                        num_condition_audio_rows=0,
                        condition_video_latents=None,
                        condition_audio_latents=None,
                        timestep_plan=row_timestep_plan,
                    )
                    if (
                        sharded_plan is not None
                        and self.device.type == "cuda"
                        and self.dtype == torch.bfloat16
                    ):
                        register_h3_to_out_tunable_tactic(
                            sharded_plan.batch_size * sharded_plan.rows_per_rank
                        )
                if latents_future is not None:
                    latents, audio_latents = self._finish_async_cpu_latents(latents_future)
                    latents_future = None
                else:
                    latents, audio_latents = self._prepare_latents(
                        num_latent_frames=num_latent_frames,
                        latent_height=latent_height,
                        latent_width=latent_width,
                        num_audio_latents=num_audio_latents,
                        generator=generator,
                        condition_latents=condition_latents,
                    )
                condition_prefix = latents[:condition_rows][None]
                audio_condition_prefix = (
                    audio_condition_latents[None]
                    if audio_condition_latents is not None
                    else audio_latents[None, :0]
                )
                if (
                    can_use_sharded_interstep
                    and resolved_static_context is not None
                    and sharded_plan is None
                ):
                    sharded_plan = prepare_sharded_step_plan(
                        resolved_static_context,
                        token_tags=token_tags,
                        cpu_video_indices=layout.video_indices,
                        cpu_audio_indices=layout.audio_indices,
                        cpu_text_indices=layout.text_indices,
                        num_condition_video_rows=condition_rows,
                        num_condition_audio_rows=audio_condition_rows,
                        condition_video_latents=condition_prefix if condition_rows > 0 else None,
                        condition_audio_latents=(
                            audio_condition_prefix if audio_condition_rows > 0 else None
                        ),
                        timestep_plan=row_timestep_plan,
                    )
                    if (
                        sharded_plan is not None
                        and self.device.type == "cuda"
                        and self.dtype == torch.bfloat16
                    ):
                        register_h3_to_out_tunable_tactic(
                            sharded_plan.batch_size * sharded_plan.rows_per_rank
                        )
                pre_tracer.mark("sharded_and_latents")
        finally:
            if latents_future is not None:
                latents_future.result()
        # H3's native time increases toward clean. Attention and graph-phase
        # scheduling use descending normalized noise, protecting both streams.
        attention_timesteps = 1.0 - torch.minimum(
            self.scheduler.timesteps, self.audio_scheduler.timesteps
        )

        vsa_metadata = None
        if vsa:
            patch = self.transformer.config.patch_size
            grid = tuple(
                size // p
                for size, p in zip(
                    (num_latent_frames, latent_height, latent_width), patch, strict=True
                )
            )
            vsa_metadata = build_h3_vsa_metadata(
                (text_indices.numel(), audio_indices.numel(), grid),
                sparse.vsa_sparsity,
                self.device,
            )

        denoise_video_init = latents[condition_rows:][None]
        denoise_audio_init = audio_latents[None]
        if sharded_plan is not None:
            denoise_video_init, denoise_audio_init = sharded_plan.slice_initial_latents(
                denoise_video_init,
                denoise_audio_init,
            )

        fused_interstep_state: Optional[_FusedInterstepState] = None
        if (
            self.device.type == "cuda"
            and denoise_video_init.dtype == torch.float32
            and denoise_audio_init.dtype == torch.float32
            and getattr(self.scheduler, "_step_index", None) is None
            and getattr(self.audio_scheduler, "_step_index", None) is None
            and (getattr(self.scheduler, "_begin_index", None) or 0) == 0
            and (getattr(self.audio_scheduler, "_begin_index", None) or 0) == 0
            and not (
                getattr(self, "cache_accelerator", None) and self.cache_accelerator.is_enabled()
            )
        ):
            v_sched = self._video_interstep_schedule
            if not schedule_matches_scheduler(v_sched, self.scheduler):
                v_sched = build_interstep_schedule(self.scheduler)
            a_sched = self._audio_interstep_schedule
            if not schedule_matches_scheduler(a_sched, self.audio_scheduler):
                a_sched = build_interstep_schedule(self.audio_scheduler)
            if (
                v_sched is not None
                and a_sched is not None
                and v_sched.num_steps == a_sched.num_steps
                and v_sched.num_steps > 0
            ):
                fused_interstep_state = _FusedInterstepState(
                    video_schedule=v_sched,
                    audio_schedule=a_sched,
                    step_flags=torch.zeros(
                        (v_sched.num_steps, 4), dtype=torch.int32, device=self.device
                    ),
                )

        step_check_tensors: list[tuple[int, torch.Tensor]] = []
        false_scalar = (
            torch.zeros((), dtype=torch.bool, device=self.device)
            if sharded_plan is not None and fused_interstep_state is None
            else None
        )

        transformer_sharder = getattr(self.transformer, "sharder", None)
        hot_cal_active = bool(
            transformer_sharder is not None
            and hasattr(transformer_sharder, "begin_hot_calibration_request")
            and transformer_sharder.begin_hot_calibration_request(
                num_steps=len(row_timestep_plan),
                shard_rows=(
                    sharded_plan.shard_rows
                    if sharded_plan is not None
                    else (
                        transformer_sharder.last_shard_rows(resolved_static_context.sequence_length)
                        if resolved_static_context is not None
                        else None
                    )
                ),
                device=self.device,
                sequence_length=(
                    resolved_static_context.sequence_length
                    if resolved_static_context is not None
                    else None
                ),
            )
        )

        def forward_fn(
            video_latents: torch.Tensor,
            extra_stream_latents: dict[str, torch.Tensor],
            index: int,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            extra_tensors: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            del timestep, encoder_hidden_states, extra_tensors
            unique_timesteps, timestep_indices = row_timestep_plan[index]
            if sharded_plan is not None:
                transformer_kwargs = dict(
                    hidden_states=video_latents,
                    audio_hidden_states=extra_stream_latents["audio"],
                    encoder_hidden_states=None,
                    timestep=attention_timesteps[index : index + 1],
                    conditioning_timesteps=unique_timesteps,
                    timestep_indices=timestep_indices,
                    token_tags=token_tags,
                    position_ids=None,
                    video_indices=video_indices,
                    audio_indices=audio_indices,
                    text_indices=text_indices,
                    return_dict=False,
                    static_context=self.resolve_transformer_inputs(static_context),
                    sharded_plan=sharded_plan,
                )
                if vsa_metadata is not None:
                    transformer_kwargs["vsa_metadata"] = vsa_metadata
                if adaln_plan is not None:
                    transformer_kwargs["precomputed_adaln"] = adaln_plan[index]
                if hot_cal_active and transformer_sharder is not None:
                    transformer_sharder.begin_hot_calibration_step(index)
                try:
                    video_gen, audio_gen = self.transformer(**transformer_kwargs)
                finally:
                    if hot_cal_active and transformer_sharder is not None:
                        transformer_sharder.end_hot_calibration_step()
                if (
                    hot_cal_active
                    and transformer_sharder is not None
                    and hasattr(transformer_sharder, "maybe_lock_warmup_calibration_after_step")
                ):
                    transformer_sharder.maybe_lock_warmup_calibration_after_step(
                        index, device=self.device
                    )
                if fused_interstep_state is not None:
                    fused_interstep_state.pending_step_index = index
                    return (
                        video_gen if video_gen.dtype == torch.float32 else video_gen.float(),
                        {
                            "audio": (
                                audio_gen if audio_gen.dtype == torch.float32 else audio_gen.float()
                            )
                        },
                    )
                assert false_scalar is not None
                v_not_fin = (
                    ~torch.isfinite(video_gen).all() if video_gen.numel() > 0 else false_scalar
                )
                v_nz = video_gen.any() if video_gen.numel() > 0 else false_scalar
                a_not_fin = (
                    ~torch.isfinite(audio_gen).all() if audio_gen.numel() > 0 else false_scalar
                )
                a_nz = audio_gen.any() if audio_gen.numel() > 0 else false_scalar
                if self.device.type == "cuda":
                    step_check_tensors.append(
                        (index, torch.stack([v_not_fin, a_not_fin, v_nz, a_nz]))
                    )
                else:
                    flags = torch.tensor(
                        [
                            int(bool(v_not_fin.item())),
                            int(bool(a_not_fin.item())),
                            int(bool(v_nz.item())),
                            int(bool(a_nz.item())),
                        ],
                        dtype=torch.int32,
                    )
                    dist.all_reduce(flags, op=dist.ReduceOp.SUM, group=sharded_plan.sharder.group)
                    v_nf, a_nf, v_nz_g, a_nz_g = flags.tolist()
                    if v_nf:
                        raise RuntimeError(
                            f"MiniMax-H3 video velocity is not finite at denoising step {index}; "
                            "refusing to emit a corrupt result."
                        )
                    if not v_nz_g:
                        raise RuntimeError(
                            f"MiniMax-H3 video velocity is all zeros at denoising step {index}; "
                            "this decodes to a blank output, so the result is rejected."
                        )
                    if a_nf:
                        raise RuntimeError(
                            f"MiniMax-H3 audio velocity is not finite at denoising step {index}; "
                            "refusing to emit a corrupt result."
                        )
                    if not a_nz_g:
                        raise RuntimeError(
                            f"MiniMax-H3 audio velocity is all zeros at denoising step {index}; "
                            "this decodes to a blank output, so the result is rejected."
                        )
                return video_gen.float(), {"audio": audio_gen.float()}

            transformer_kwargs = dict(
                hidden_states=(
                    video_latents
                    if condition_rows == 0
                    else torch.cat((condition_prefix, video_latents), dim=1)
                ),
                audio_hidden_states=(
                    extra_stream_latents["audio"]
                    if audio_condition_rows == 0
                    else torch.cat((audio_condition_prefix, extra_stream_latents["audio"]), dim=1)
                ),
                encoder_hidden_states=None,
                timestep=attention_timesteps[index : index + 1],
                conditioning_timesteps=unique_timesteps,
                timestep_indices=timestep_indices,
                token_tags=token_tags,
                position_ids=None,
                video_indices=video_indices,
                audio_indices=audio_indices,
                text_indices=text_indices,
                return_dict=False,
                static_context=self.resolve_transformer_inputs(static_context),
            )
            if vsa_metadata is not None:
                transformer_kwargs["vsa_metadata"] = vsa_metadata
            if adaln_plan is not None:
                transformer_kwargs["precomputed_adaln"] = adaln_plan[index]
            if hot_cal_active and transformer_sharder is not None:
                transformer_sharder.begin_hot_calibration_step(index)
            try:
                video_velocity, audio_velocity = self.transformer(**transformer_kwargs)
            finally:
                if hot_cal_active and transformer_sharder is not None:
                    transformer_sharder.end_hot_calibration_step()
            if (
                hot_cal_active
                and transformer_sharder is not None
                and hasattr(transformer_sharder, "maybe_lock_warmup_calibration_after_step")
            ):
                transformer_sharder.maybe_lock_warmup_calibration_after_step(
                    index, device=self.device
                )
            video_gen = (
                video_velocity if condition_rows == 0 else video_velocity[:, condition_rows:]
            )
            audio_gen = (
                audio_velocity
                if audio_condition_rows == 0
                else audio_velocity[:, audio_condition_rows:]
            )
            if fused_interstep_state is not None:
                fused_interstep_state.pending_step_index = index
                return (
                    video_gen if video_gen.dtype == torch.float32 else video_gen.float(),
                    {
                        "audio": (
                            audio_gen if audio_gen.dtype == torch.float32 else audio_gen.float()
                        )
                    },
                )
            if self.device.type == "cuda":
                step_check_tensors.append(
                    (
                        index,
                        torch.stack(
                            [
                                torch.isfinite(video_gen).all(),
                                video_gen.any(),
                                torch.isfinite(audio_gen).all(),
                                audio_gen.any(),
                            ]
                        ),
                    )
                )
            else:
                _check_denoise_step(video_gen, "video", index)
                _check_denoise_step(audio_gen, "audio", index)
            return video_gen.float(), {"audio": audio_gen.float()}

        pre_tracer.finish(seq_len=int(text_indices.numel()))
        timer.mark_denoise_start()
        self._active_interstep_state = fused_interstep_state
        try:
            with self.offloader.context_if_requested("transformer"):
                generated_latents, extra_latents = self.denoise(
                    latents=denoise_video_init,
                    scheduler=self.scheduler,
                    prompt_embeds=prompt_embeds,
                    guidance_scale=1.0,
                    forward_fn=forward_fn,
                    extra_streams={"audio": (denoise_audio_init, self.audio_scheduler)},
                    extra_stream_timesteps={"audio": self.audio_scheduler.timesteps},
                )
            if sharded_plan is not None:
                # Pipeline the tiny 784-byte check all_reduce and the 14.5 MB final latent
                # gather asynchronously on the current stream before the single host sync.
                reduced_flags = None
                use_fused_flags = (
                    fused_interstep_state is not None and fused_interstep_state.steps_recorded > 0
                )
                if use_fused_flags:
                    assert fused_interstep_state is not None
                    reduced_flags = fused_interstep_state.step_flags[
                        : fused_interstep_state.steps_recorded
                    ]
                    dist.all_reduce(
                        reduced_flags, op=dist.ReduceOp.SUM, group=sharded_plan.sharder.group
                    )
                elif step_check_tensors:
                    reduced_flags = torch.stack([f for _, f in step_check_tensors]).to(torch.int32)
                    dist.all_reduce(
                        reduced_flags, op=dist.ReduceOp.SUM, group=sharded_plan.sharder.group
                    )
                generated_latents, gathered_audio = sharded_plan.gather_latents(
                    generated_latents,
                    extra_latents["audio"],
                )
                extra_latents = {**extra_latents, "audio": gathered_audio}
                if reduced_flags is not None:
                    check_results = reduced_flags.tolist()
                    step_indices: Iterable[int] = (
                        range(fused_interstep_state.steps_recorded)
                        if use_fused_flags and fused_interstep_state is not None
                        else [step_idx for step_idx, _ in step_check_tensors]
                    )
                    _validate_step_check_results(step_indices, check_results)
            if hot_cal_active and transformer_sharder is not None:
                transformer_sharder.finalize_hot_calibration_request(device=self.device)
                hot_cal_active = False
        finally:
            if hot_cal_active and transformer_sharder is not None:
                transformer_sharder.abort_hot_calibration_request()
                hot_cal_active = False
            self._active_interstep_state = None
            used_sharded_interstep = sharded_plan is not None
            adaln_plan = None
            sharded_plan = None
        if not used_sharded_interstep:
            if fused_interstep_state is not None and fused_interstep_state.steps_recorded > 0:
                check_results = fused_interstep_state.step_flags[
                    : fused_interstep_state.steps_recorded
                ].tolist()
                _validate_step_check_results(
                    range(fused_interstep_state.steps_recorded),
                    check_results,
                )
            elif step_check_tensors:
                check_results = torch.stack([flags for _, flags in step_check_tensors]).tolist()
                for (step_idx, _), (v_fin, v_nz, a_fin, a_nz) in zip(
                    step_check_tensors, check_results, strict=True
                ):
                    if not v_fin:
                        raise RuntimeError(
                            f"MiniMax-H3 video velocity is not finite at denoising step {step_idx}; "
                            "refusing to emit a corrupt result."
                        )
                    if not v_nz:
                        raise RuntimeError(
                            f"MiniMax-H3 video velocity is all zeros at denoising step {step_idx}; "
                            "this decodes to a blank output, so the result is rejected."
                        )
                    if not a_fin:
                        raise RuntimeError(
                            f"MiniMax-H3 audio velocity is not finite at denoising step {step_idx}; "
                            "refusing to emit a corrupt result."
                        )
                    if not a_nz:
                        raise RuntimeError(
                            f"MiniMax-H3 audio velocity is all zeros at denoising step {step_idx}; "
                            "this decodes to a blank output, so the result is rejected."
                        )
        latents = (
            generated_latents[0]
            if condition_rows == 0
            else torch.cat((condition_prefix, generated_latents), dim=1)[0]
        )
        audio_latents = extra_latents["audio"][0]
        if output_type == "latent":
            timer.mark_post_start()
            timer.mark_end()
            return timer.fill(
                PipelineOutput(
                    video=latents[layout.num_condition_video_rows :],
                    audio=audio_latents,
                    frame_rate=float(MINIMAX_H3_FPS),
                    audio_sample_rate=int(self.audio_vae.config.sampling_rate),
                )
            )
        timer.mark_post_start()
        video, audio = self.decode_latents(
            latents,
            decode_fn=lambda rows: self._decode_video(
                rows,
                layout.num_condition_video_rows,
                num_latent_frames,
                latent_height,
                latent_width,
            ),
            extra_latents={
                "audio": (audio_latents, lambda rows: self._decode_audio(rows, num_audio_latents))
            },
        )
        timer.mark_end()
        logger.info(f"MiniMax-H3 inference completed in {time.time() - pipeline_start:.2f}s")
        return timer.fill(
            PipelineOutput(
                video=video,
                audio=audio,
                frame_rate=float(MINIMAX_H3_FPS),
                audio_sample_rate=int(self.audio_vae.config.sampling_rate),
            )
        )

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        with self._execution_context():
            if self.workflow != "ref2va":
                if (
                    _pre_te_warmup_enabled()
                    and self._loads_text_encoder_on_this_rank
                    and getattr(self, "_text_encoder_is_fused", False)
                    and self.text_encoder is not None
                    and self.device.type == "cuda"
                    and "text_encoder" not in self.offloader.requested_components()
                    and hasattr(self.text_encoder, "warmup_cuda_graphs")
                ):
                    captured = self.text_encoder.warmup_cuda_graphs()
                    if captured:
                        logger.info(
                            "MiniMax-H3 pre-captured text encoder CUDA graph buckets: %s",
                            captured,
                        )
                if _pre_te_warmup_enabled() and self.world_size > 1 and dist.is_initialized():
                    dist.barrier()
                vae_warmup_ctx = (
                    self.vae.startup_warmup_context()
                    if self.vae is not None and hasattr(self.vae, "startup_warmup_context")
                    else nullcontext()
                )
                transformer_sharder = getattr(self.transformer, "sharder", None)
                sharder_warmup_ctx = (
                    transformer_sharder.startup_warmup_context()
                    if transformer_sharder is not None
                    and hasattr(transformer_sharder, "startup_warmup_context")
                    else nullcontext()
                )
                with vae_warmup_ctx, sharder_warmup_ctx:
                    self.forward(
                        prompt="warmup",
                        seed=42,
                        height=height,
                        width=width,
                        num_frames=num_frames,
                        frame_rate=float(MINIMAX_H3_FPS),
                        num_inference_steps=steps,
                    )
                reserved = _reserve_pre_denoise_scratch_pool(self.device)
                if reserved > 0 and self.rank == 0:
                    logger.info(
                        "MiniMax-H3 pre-warmed CUDACachingAllocator pre_denoise "
                        "scratch pools (%.1f MiB, r5_pre_opt=%s).",
                        reserved / (1024.0 * 1024.0),
                        r5_pre_opt_enabled(),
                    )

    def torch_compile(self) -> None:
        """Apply graph-off torch.compile to transformer blocks and video VAE decoder blocks."""
        with self._execution_context():
            self._remove_nccl_window_tensor_scope_hooks()
            tc_config = self.pipeline_config.torch_compile
            compile_mode = "default, CUDA-Graph-OFF"

            for name, model in self.transformer_quant_models():
                if model is None:
                    logger.warning(f"torch.compile: component {name!r} not found, skipping")
                    continue
                blocks_attr = self._find_transformer_blocks(model)
                if blocks_attr:
                    for block_name in blocks_attr:
                        blocks = getattr(model, block_name)
                        logger.info(
                            f"torch.compile: {name}.{block_name} "
                            f"({len(blocks)} blocks, mode={compile_mode})"
                        )
                        compiled_blocks = [
                            compile_graph_off(block, fullgraph=tc_config.enable_fullgraph)
                            for block in blocks
                        ]
                        setattr(model, block_name, torch.nn.ModuleList(compiled_blocks))
                else:
                    logger.info(f"torch.compile: {name} (whole module, mode={compile_mode})")
                    compiled = compile_graph_off(model, fullgraph=tc_config.enable_fullgraph)
                    self.set_submodule(name, compiled)
            self._publish_denoise_step(None)
            self._install_nccl_window_tensor_scope_hooks()

            if self.vae is not None:
                blocks = self.vae.decoder.transformer_blocks
                self.vae.decoder.transformer_blocks = torch.nn.ModuleList(
                    compile_graph_off(block, fullgraph=tc_config.enable_fullgraph)
                    for block in blocks
                )
