# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin deployment-specific MiniMax-H3 target for unquantized BF16 dense attention on 8x SM100 (U8, graph-off)."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import Any, Iterator, Optional

import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm.logger import logger

from .h3_pipeline.pipeline import MiniMaxH3Pipeline
from .kernels.fmha_delegation import fmha_delegation_request_scope
from .ops.graph_off_policy import compile_graph_off, graph_off_execution_context
from .ops.target_policy import target_policy_context
from .policy import TARGET_POLICY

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


def _matches_target_local(config: DiffusionPipelineConfig) -> bool:
    primary = _get_primary_pretrained_config(config)
    if primary is not None and getattr(primary, "_fasth3_manifest", None):
        return False
    if getattr(config, "cache", None) is not None:
        return False
    if getattr(config, "runtime_lora", None) is not None:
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
    if tc_cfg is not None and not getattr(tc_cfg, "enable", True):
        return False
    if not _is_sm100_cuda_device(config):
        return False
    return True


def matches_target(config: DiffusionPipelineConfig, checkpoint_dir: Optional[str] = None) -> bool:
    """Strict, job-unanimous routing predicate for MiniMax-H3 BF16 SM100 Ulysses-8 graph-off."""
    del checkpoint_dir
    local_ok = _matches_target_local(config)
    return _reconcile_unanimous_match(local_ok, config)


class H3Bf16Sm100U8Pipeline(MiniMaxH3Pipeline):
    """Deployment-specific thin target for MiniMax-H3 BF16 dense attention on 8x SM100 (U8, graph-off)."""

    @contextmanager
    def _execution_context(self) -> Iterator[None]:
        """Scope target policy AND graph-off compiler settings strictly to target execution."""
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
        import copy
        from dataclasses import is_dataclass, replace

        cfg = copy.copy(pipeline_config)
        attn = getattr(cfg, "attention", None)
        if (
            attn is not None
            and str(getattr(attn, "backend", "") or "").upper() == "CUTEDSL"
            and getattr(attn, "quant_attention_config", None) is None
            and getattr(attn, "sparse_attention_config", None) is None
        ):
            cfg.attention = attn.model_copy(update={"backend": "FLASHINFER"})
        tc = getattr(cfg, "torch_compile", None)
        if tc is not None and getattr(tc, "enable_autotune", False):
            cfg.torch_compile = tc.model_copy(update={"enable_autotune": False})
        if getattr(cfg, "model_configs", None):
            new_mc = dict(cfg.model_configs)
            for k, v in new_mc.items():
                v_attn = getattr(v, "attention", None)
                if (
                    v_attn is not None
                    and str(getattr(v_attn, "backend", "") or "").upper() == "CUTEDSL"
                    and getattr(v_attn, "quant_attention_config", None) is None
                    and getattr(v_attn, "sparse_attention_config", None) is None
                ):
                    updated_attn = v_attn.model_copy(update={"backend": "FLASHINFER"})
                    if hasattr(v, "model_copy"):
                        new_mc[k] = v.model_copy(update={"attention": updated_attn})
                    elif is_dataclass(v):
                        new_mc[k] = replace(v, attention=updated_attn)
                    else:
                        v_copy = copy.copy(v)
                        v_copy.attention = updated_attn
                        new_mc[k] = v_copy
            cfg.model_configs = new_mc
        return cfg

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        pipeline_config = self._normalize_pipeline_config(pipeline_config)
        self._target_policy = TARGET_POLICY
        with self._execution_context():
            self._configure_target_policy(pipeline_config)
            super().__init__(pipeline_config)

    def cleanup(self) -> None:
        with self._execution_context():
            super().cleanup()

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
