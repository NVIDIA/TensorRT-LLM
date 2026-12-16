# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight loading: Kimi K3.1 Pro (NVFP4) / sm_103 / dep.

Loads the official ModelOpt NVFP4 checkpoint (MXFP8 KDA projections and shared experts,
NVFP4 group-16 MegaMoE routed experts, BF16 MLA/dense/trunk).
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Set, Tuple

import torch
from safetensors import safe_open
from torch import nn

from tensorrt_llm.logger import logger
from tensorrt_llm.quantization import QuantAlgo

from ..kernels.host_embedding import HostEmbedding
from ..ops.attention.dsa_packed_proj import pack_dsa_hidden_projection
from ..ops.attention.dsa_prefill_share import disagg_role
from ..ops.common.checkpoint_io import read_safetensors_slices
from ..ops.gemm.mxfp8_linear import K31Mxfp8Linear
from ..ops.moe.shared_gate_situ import ContextSharedMLP
from .ops.gemm.kda_verify_group import GROUP_SIZE
from .ops.gemm.tray_weights import TrayWeights
from .ops.moe.dep_nvfp4_megamoe import load_mega_nvfp4_expert

#: Threads of the per-expert loader.
_EXPERT_LOAD_THREADS = 4

LANG_PREFIX = "language_model."
#: Key prefixes of the vision tower's checkpoint weights.
VISION_TOWER_PREFIX = "vision_tower."
PROJECTOR_PREFIX = "mm_projector."
VISION_PREFIXES = (VISION_TOWER_PREFIX, PROJECTOR_PREFIX)


class CheckpointWeights(dict):
    """Checkpoint name -> tensor (or lazy safetensors slice) for one load.

    ``checkpoint_dir`` is the directory the entries were read from: the routed-expert loader re-opens its shard files
    there. ``checkpoint_prefix`` is the prefix :func:`strip_prefix` removed from the names, which that loader puts back
    to look a name up in the checkpoint's index.
    """

    checkpoint_dir: Optional[str] = None
    checkpoint_prefix: str = ""


def strip_prefix(weights: Mapping[str, Any], prefix: str) -> CheckpointWeights:
    """The entries of ``weights`` whose name starts with ``prefix``, in their order, named without the prefix.

    The result records ``prefix`` and the ``checkpoint_dir`` of ``weights`` (if it has one).
    """
    out = CheckpointWeights(
        (name[len(prefix) :], value) for name, value in weights.items() if name.startswith(prefix)
    )
    out.checkpoint_prefix = prefix
    checkpoint_dir = getattr(weights, "checkpoint_dir", None)
    if checkpoint_dir is not None:
        out.checkpoint_dir = checkpoint_dir
    return out


def tp_shard(
    tensor: torch.Tensor, tp_size: int, tp_rank: int, dim: int, device: torch.device
) -> torch.Tensor:
    """Rank ``tp_rank``'s part of ``tensor`` split ``tp_size`` ways along ``dim``, moved to ``device``.

    Every part is ``ceil(width / tp_size)`` wide except the last, which keeps the remainder (ranks past the end get an
    empty part). The whole tensor is returned when ``tp_size <= 1``, when the tensor has no axis ``dim`` (a 1-D tensor
    split along dim 1), or when that axis has width 1. A whole tensor already on ``device`` is returned as is.
    """
    if tp_size <= 1 or tensor.dim() <= dim:
        return tensor.to(device)
    width = tensor.shape[dim]
    if width == 1:
        return tensor.to(device)
    part = -(-width // tp_size)
    index = [slice(None)] * tensor.dim()
    index[dim] = slice(tp_rank * part, min((tp_rank + 1) * part, width))
    return tensor[tuple(index)].to(device)


def _brief(value: Any, depth: int = 0) -> str:
    """A short description of a job argument for the failure log: plain values as such, containers by their first
    items, anything else (a parameter, a module) by its type.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return repr(value)
    if isinstance(value, (tuple, list, set, frozenset)) and depth < 2:
        items = list(value)
        shown = ", ".join(_brief(item, depth + 1) for item in items[:4])
        return f"({shown}{', ...' if len(items) > 4 else ''})"
    return type(value).__name__


def run_in_threads(func: Callable[..., Any], jobs: Iterable[tuple], num_workers: int) -> None:
    """Call ``func(*job)`` for every job on ``num_workers`` threads and wait for all of them.

    The first failure seen as the jobs finish is logged with its job and re-raised once the pool has drained.
    """
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(func, *job): job for job in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception:
                logger.error(f"{func.__name__} failed on job {_brief(futures[future])}")
                raise


def split_keys(keys) -> tuple[list[str], list[str], list[str]]:
    """``(language-model keys, vision keys, unknown keys)`` of a checkpoint's key set."""
    lang, vision, unknown = [], [], []
    for key in keys:
        if key.startswith(LANG_PREFIX):
            lang.append(key)
        elif key.startswith(VISION_PREFIXES):
            vision.append(key)
        else:
            unknown.append(key)
    return lang, vision, unknown


_MLA_DERIVED_PARAM_SUFFIXES = (
    ".self_attn.k_b_proj_trans",
    ".self_attn.v_b_proj",
)


def _has_weights(module: nn.Module) -> bool:
    """False once ``modeling_utils.remove_weights()`` has stripped a module.

    Post-load finalization walks every decoder layer, so it must skip layers
    whose parameters were dropped — the layer-wise benchmarks keep only the
    profiled slice resident.
    """
    return not getattr(module, "_weights_removed", False)


class ExpertCkptSpec(NamedTuple):
    """How one routed-expert quantization is spelled and loaded."""

    # Per-``w{1,2,3}`` checkpoint tensor suffixes this layout stores. Every
    # combination is required: a missing one fails the key plan.
    kinds: Tuple[str, ...]
    loader: Callable[..., None]
    # Set of filled slots the loader maintains, checked after the load.
    loaded_slots_attr: str


def trunk_parameters(llm) -> Dict[str, torch.nn.Parameter]:
    """Named parameters of the trunk only. Spec-dec draft modules
    (the DFlash2 drafter, ``draft_model``)
    live in a separate checkpoint loaded by
    ModelLoader.load_draft_weights, not in the target checkpoint. MLA
    K/V absorb Parameters are derived by the KV-B loader and are likewise
    excluded from checkpoint jobs.
    """
    return {
        name: param
        for name, param in llm.named_parameters()
        if not name.startswith("draft_model.") and not name.endswith(_MLA_DERIVED_PARAM_SUFFIXES)
    }


def _validate_checkpoint_keys(
    llm, weights: Dict[str, torch.Tensor], expected_keys: Set[str], prefix: str
) -> None:
    """Key-set validation (both directions): every expected key must be
    present; any other checkpoint key warns, except the expected leftovers:
    other ranks' routed experts and the keys of layers the model does not
    hold (past a truncated config's last layer, or whose weights were
    removed).
    """
    ckpt_keys = set(weights.keys())
    relevant_ckpt_keys = {
        k for k in ckpt_keys if not (k.startswith("vision_tower.") or k.startswith("mm_projector."))
    }
    missing = sorted(expected_keys - ckpt_keys)
    if missing:
        raise KeyError(
            f"Kimi K3.1 load_weights: {len(missing)} expected checkpoint "
            f"keys are missing, e.g. {missing[:10]}"
        )
    unexpected = relevant_ckpt_keys - expected_keys
    layers = llm.model.layers
    layer_prefix = f"{prefix}model.layers."

    def held_layer(key: str) -> bool:
        index = key[len(layer_prefix) :].split(".", 1)[0]
        return index.isdigit() and int(index) < len(layers) and _has_weights(layers[int(index)])

    surprising = sorted(
        k
        for k in unexpected
        if ".block_sparse_moe.experts." not in k
        and (not k.startswith(layer_prefix) or held_layer(k))
    )
    if surprising:
        logger.warning(
            f"Kimi K3.1 load_weights: {len(surprising)} unmatched "
            f"checkpoint keys, e.g. {surprising[:10]}"
        )


def _load_expert_slices_base(
    llm,
    weights: Dict[str, torch.Tensor],
    expert_jobs: List[Tuple[nn.Module, str]],
) -> None:
    """Load the rank-local NVFP4 expert slices of every MoE layer into
    the routed-expert slots, then verify every real expert and clear any padding.
    """
    device = next(llm.parameters()).device
    # Startup accounting, logged once below: checkpoint reads (bytes and
    # thread-summed time) and the per-expert loader (reads, H2D
    # copy, shuffle, scale interleave; thread-summed).
    load_threads = _EXPERT_LOAD_THREADS
    load_stats = {
        "read_s": 0.0,
        "read_bytes": 0,
        "expert_s": 0.0,
        "experts": 0,
    }
    stats_lock = threading.Lock()
    load_start = time.perf_counter()

    def timed_read(get):
        def read(key):
            start = time.perf_counter()
            tensor = get(key)
            elapsed = time.perf_counter() - start
            nbytes = tensor.numel() * tensor.element_size()
            with stats_lock:
                load_stats["read_s"] += elapsed
                load_stats["read_bytes"] += nbytes
            return tensor

        return read

    def load_expert(
        moe: nn.Module,
        base: str,
        local_slot_id: int,
        expert_idx: int,
        get_tensor,
    ):
        """Load checkpoint expert ``expert_idx`` into local slot ``local_slot_id``."""
        if device.type == "cuda":
            torch.cuda.set_device(device)
        start = time.perf_counter()
        moe.expert_ckpt_spec.loader(
            moe.routed_experts,
            base,
            expert_idx,
            moe.local_expert_ids[local_slot_id],
            local_slot_id,
            timed_read(get_tensor),
        )
        with stats_lock:
            load_stats["expert_s"] += time.perf_counter() - start
            load_stats["experts"] += 1

    def load_experts_from_weights(moe: nn.Module, base: str):
        for local_slot_id, expert_idx in enumerate(moe.ckpt_expert_ids):
            load_expert(
                moe,
                base,
                local_slot_id,
                expert_idx,
                lambda key: _materialize(weights[key]),
            )

    # ---- routed-expert slots: file-grouped streaming ----
    # The shared lazy ``weights`` dict keeps every shard mapped for the
    # whole load, so the pages it touches cannot be dropped until the load
    # ends (fadvise skips mapped pages). The expert slices are ~90 GB of
    # distinct pages per rank, which with 4 ranks per node overruns the
    # job's memory limit. So the rank-local expert tensors are grouped by
    # shard file and each file is streamed through a short-lived handle:
    # open -> copy -> close (unmap) -> fadvise(DONTNEED).
    # The directory is the one the lazy loader opened; the config's
    # ``_name_or_path`` (empty under transformers 5) is only a fallback.
    ckpt_dir = getattr(weights, "checkpoint_dir", None) or getattr(
        llm.model_config.pretrained_config, "_name_or_path", None
    )
    index_path = os.path.join(ckpt_dir or "", "model.safetensors.index.json")
    checkpoint_prefix = getattr(weights, "checkpoint_prefix", "")

    def checkpoint_key(key: str) -> str:
        return f"{checkpoint_prefix}{key}"

    if expert_jobs and ckpt_dir and os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        per_file: Dict[str, list] = {}
        per_file_keys: Dict[str, list] = {}
        split_file_jobs = []
        for moe, base in expert_jobs:
            spec = moe.expert_ckpt_spec
            for local_slot_id, expert_idx in enumerate(moe.ckpt_expert_ids):
                keys = [
                    f"{base}.{expert_idx}.{w}.{kind}"
                    for w in ("w1", "w2", "w3")
                    for kind in spec.kinds
                ]
                files = {weight_map[checkpoint_key(key)] for key in keys}
                job = (moe, base, local_slot_id, expert_idx)
                if len(files) == 1:
                    file_name = files.pop()
                    per_file.setdefault(file_name, []).append(job)
                    per_file_keys.setdefault(file_name, []).extend(keys)
                else:
                    split_file_jobs.append((job, files))

        def drop_file_pages(file_name: str):
            path = os.path.join(ckpt_dir, file_name)
            try:
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass

        # Read this rank's byte ranges of a shard (merged across gaps under
        # 1 MiB) with large preadv calls into a per-thread pinned host buffer
        # and serve its expert tensors as views of it. Tensors are stored
        # sorted by name, so experts 0..N/ep-1 (rank 0) are spread over the
        # whole shard (experts 0, 1, 10-19, 100-...) while every other rank's
        # slice is one compact region; copying them to the GPU straight out of
        # the safetensors mapping would fault the file in page by page, which
        # is random access for rank 0. Any problem (an unknown dtype, a short
        # read) falls back to the mapping.
        pread_buffers = threading.local()

        def pread_buffer(nbytes: int) -> torch.Tensor:
            buf = getattr(pread_buffers, "buf", None)
            if buf is None or buf.numel() < nbytes:
                pread_buffers.buf = None
                buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=device.type == "cuda")
                pread_buffers.buf = buf
            return buf

        def read_file_tensors(file_name: str) -> Optional[Dict[str, torch.Tensor]]:
            return read_safetensors_slices(
                os.path.join(ckpt_dir, file_name),
                [checkpoint_key(key) for key in per_file_keys[file_name]],
                pread_buffer,
            )

        def load_expert_file(file_name: str, jobs: list):
            if device.type == "cuda":
                torch.cuda.set_device(device)
            read_start = time.perf_counter()
            try:
                tensors = read_file_tensors(file_name)
            except (OSError, ValueError, KeyError, RuntimeError):
                tensors = None
            if tensors is not None:
                # Bytes are counted when the loaders take the views.
                with stats_lock:
                    load_stats["read_s"] += time.perf_counter() - read_start
                try:
                    for moe, base, local_slot_id, expert_idx in jobs:
                        load_expert(
                            moe,
                            base,
                            local_slot_id,
                            expert_idx,
                            lambda key: tensors[checkpoint_key(key)],
                        )
                finally:
                    # A subsequent shard can reuse this pinned buffer even after a failed pack.
                    if device.type == "cuda":
                        torch.cuda.current_stream(device).synchronize()
                drop_file_pages(file_name)
                return
            path = os.path.join(ckpt_dir, file_name)
            with safe_open(path, framework="pt", device="cpu") as fh:
                for moe, base, local_slot_id, expert_idx in jobs:
                    load_expert(
                        moe,
                        base,
                        local_slot_id,
                        expert_idx,
                        lambda key: fh.get_tensor(checkpoint_key(key)),
                    )
            # Handle closed -> pages unmapped -> the drop takes effect.
            drop_file_pages(file_name)

        def load_split_file_expert(job, files):
            if device.type == "cuda":
                torch.cuda.set_device(device)
            with ExitStack() as stack:
                handles = {
                    file_name: stack.enter_context(
                        safe_open(os.path.join(ckpt_dir, file_name), framework="pt", device="cpu")
                    )
                    for file_name in files
                }

                def get_tensor(key):
                    source_key = checkpoint_key(key)
                    return handles[weight_map[source_key]].get_tensor(source_key)

                load_expert(*job, get_tensor)
            for file_name in files:
                drop_file_pages(file_name)

        run_in_threads(load_expert_file, sorted(per_file.items()), num_workers=load_threads)
        run_in_threads(load_split_file_expert, split_file_jobs, num_workers=load_threads)
    else:
        # Falling back is a silent loss of the whole point of the block
        # above: the shared lazy dict keeps every shard mapped, which is
        # the OOM this streaming path exists to avoid. Say so.
        if expert_jobs:
            logger.warning(
                f"Kimi K3.1: no safetensors index at '{index_path}', so routed "
                "experts are loaded from the shared lazy weight dict instead "
                "of being streamed per shard file. Every shard stays mapped "
                "for the whole load, which can exhaust host memory with several ranks per node."
            )
        run_in_threads(load_experts_from_weights, expert_jobs, num_workers=load_threads)

    for moe, base in expert_jobs:
        spec = moe.expert_ckpt_spec
        experts = moe.routed_experts
        loaded_slots = getattr(experts, spec.loaded_slots_attr, set())
        real_slots = experts.expert_size_per_partition
        if getattr(experts, "_padded_ep_size", 0):
            real_slots = len(experts.initial_local_expert_ids)
        expected_slots = set(range(real_slots))
        if loaded_slots != expected_slots:
            missing_slots = sorted(expected_slots - loaded_slots)
            raise RuntimeError(
                "Kimi K3.1 streaming expert loading did not fill all routed-expert "
                f"slots; missing {missing_slots[:10]}."
            )
        if real_slots < experts.expert_size_per_partition:
            for plane in experts.parameters(recurse=False):
                plane.detach()[real_slots:].zero_()
        if (
            getattr(experts, "share_expert_weights", None)
            and experts.layer_load_balancer is not None
        ):
            experts.share_expert_weights()
    wall = time.perf_counter() - load_start
    logger.info(
        f"Kimi K3.1: expert slices: {load_stats['experts']} experts, "
        f"{load_stats['read_bytes'] / 2**30:.1f} GiB read in {load_stats['read_s']:.1f}s, "
        f"per-expert load {load_stats['expert_s']:.1f}s (incl. reads, thread-summed), "
        f"wall {wall:.1f}s, "
        f"{load_threads} threads"
    )


_GATE_UP_FUSED_SUFFIXES = (".gate_up_proj.weight", ".gate_up_proj.weight_scale")

EXPERT_CKPT_SPECS = {
    QuantAlgo.NVFP4: ExpertCkptSpec(
        kinds=("weight", "weight_scale", "weight_scale_2", "input_scale"),
        loader=load_mega_nvfp4_expert,
        loaded_slots_attr="_mega_nvfp4_loaded_slots",
    ),
}


def expert_ckpt_spec(quant_algo: Optional[QuantAlgo]) -> ExpertCkptSpec:
    """Return the NVFP4 routed-expert checkpoint spec for ``quant_algo``."""
    spec = EXPERT_CKPT_SPECS.get(quant_algo)
    if spec is None:
        raise NotImplementedError(
            f"Kimi K3.1 NVFP4 routed experts are quantized as {quant_algo}, for which "
            "no per-expert checkpoint layout is known. Supported: "
            f"{sorted(a.name for a in EXPERT_CKPT_SPECS)}."
        )
    return spec


class _ZeroDSafeWeights:
    """Lazy mapping adapter that materializes 0-D safetensors slices via ``[()]``."""

    def __init__(self, weights: Mapping[str, Any]) -> None:
        self._weights = weights
        checkpoint_dir = getattr(weights, "checkpoint_dir", None)
        if checkpoint_dir is not None:
            self.checkpoint_dir = checkpoint_dir
        self.checkpoint_prefix = getattr(weights, "checkpoint_prefix", "")

    def __getitem__(self, key: str) -> Any:
        value = self._weights[key]
        if (
            not isinstance(value, torch.Tensor)
            and hasattr(value, "get_shape")
            and len(value.get_shape()) == 0
        ):
            return value[()]
        return value

    def __iter__(self):
        return iter(self._weights)

    def __len__(self) -> int:
        return len(self._weights)

    def __contains__(self, key: object) -> bool:
        return key in self._weights

    def keys(self):
        return self._weights.keys()


def _materialize(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "get_shape") and len(value.get_shape()) == 0:
        return value[()]
    return value[:]


def _read_trunk(
    weights: Mapping[str, Any],
    ckpt_key: str,
    dtype: torch.dtype,
    *,
    shard: tuple[tuple[int, int], slice] | None = None,
) -> torch.Tensor:
    """Read a checkpoint tensor or row slice, preserving E4M3 and UE8M0 bytes."""
    value = weights[ckpt_key]
    if shard is None:
        src = _materialize(value)
    else:
        expected_shape, rows = shard
        shape = value.shape if isinstance(value, torch.Tensor) else value.get_shape()
        if tuple(shape) != expected_shape:
            raise ValueError(f"{ckpt_key}: expected {expected_shape}, got {tuple(shape)}")
        src = value[rows]
    fp8 = torch.float8_e4m3fn
    if (src.dtype == fp8) != (dtype == fp8) or (dtype == torch.uint8 and src.dtype != torch.uint8):
        raise ValueError(
            f"Kimi K3.1: {ckpt_key} is {src.dtype}, the target loads it as {dtype}: "
            "MXFP8 projections load E4M3 weights and UE8M0 uint8 scales, BF16/FP32 trunk "
            "parameters refuse unscaled FP8"
        )
    return src


def _gate_up_ckpt_keys(fused_key: str) -> Tuple[str, str]:
    """Checkpoint ``(gate_proj, up_proj)`` keys for fused ``gate_up_proj.{weight,weight_scale}``."""
    return (
        fused_key.replace(".gate_up_proj.", ".gate_proj."),
        fused_key.replace(".gate_up_proj.", ".up_proj."),
    )


def _shard_head_major_param(
    name: str,
    src: torch.Tensor,
    param: torch.nn.Parameter,
    *,
    model_tp_rank: int,
) -> torch.Tensor:
    """TP-shard a shared-expert / dense-MLP ``down_proj`` weight or scale when sharded."""
    if src.shape == param.shape:
        return src
    if name.endswith((".down_proj.weight", ".down_proj.weight_scale")) and (
        ".shared_experts." in name or ".mlp." in name
    ):
        assert src.shape[1] % param.shape[1] == 0, (
            f"{name}: checkpoint input dim {src.shape[1]} is not "
            f"divisible by param input dim {param.shape[1]}"
        )
        tp = src.shape[1] // param.shape[1]
        return tp_shard(src, tp, model_tp_rank % tp, 1, param.device)
    return src


def checkpoint_name_plan(
    llm, prefix: str
) -> Tuple[Dict[str, str], Set[str], List[Tuple[nn.Module, str]]]:
    """Return ``(name_map, expected_keys, expert_jobs)`` including MXFP8 scale parameters."""
    params = trunk_parameters(llm)
    expected_keys: Set[str] = set()
    name_map: Dict[str, str] = {}
    for name in params:
        if ".routed_experts." in name:
            continue
        if name == "lm_head.weight":
            ckpt_key = prefix + "lm_head.weight"
        elif ".linear_attn." in name:
            ckpt_key = prefix + name.replace(".linear_attn.", ".self_attn.")
        else:
            ckpt_key = prefix + name.replace(".self_attn.mqa.indexer.", ".self_attn.indexer.")
        name_map[name] = ckpt_key
        if name.endswith(_GATE_UP_FUSED_SUFFIXES):
            expected_keys.update(_gate_up_ckpt_keys(ckpt_key))
        else:
            expected_keys.add(ckpt_key)

    expert_jobs: List[Tuple[nn.Module, str]] = []
    for layer_idx, layer in enumerate(llm.model.layers):
        if getattr(layer, "block_sparse_moe", None) is None or not _has_weights(layer):
            continue
        moe = layer.block_sparse_moe
        base = f"{prefix}model.layers.{layer_idx}.block_sparse_moe.experts"
        kinds = moe.expert_ckpt_spec.kinds
        expert_ids = set(moe.ckpt_expert_ids)
        balancer = moe.routed_experts.layer_load_balancer
        if balancer is not None and balancer.updates_enabled:
            expert_ids.update(balancer.get_load_expert_ids())
            for expert_idx in range(moe.routed_experts.num_experts):
                for proj in ("w1", "w2", "w3"):
                    expected_keys.add(f"{base}.{expert_idx}.{proj}.weight")
        for expert_idx in expert_ids:
            for w in ("w1", "w2", "w3"):
                for kind in kinds:
                    expected_keys.add(f"{base}.{expert_idx}.{w}.{kind}")
        expert_jobs.append((moe, base))
    for index, layer in enumerate(llm.model.layers):
        if getattr(layer, "is_kda", True) or not _has_weights(layer):
            continue
        expected_keys.add(f"{prefix}model.layers.{index}.self_attn.q_a_proj.weight")
    return name_map, expected_keys, expert_jobs


def _load_trunk_params(
    llm,
    weights: Mapping[str, Any],
    params: Dict[str, torch.nn.Parameter],
    name_map: Dict[str, str],
) -> int:
    """Load non-expert trunk parameters (BF16/FP32 and MXFP8 weights + scales) concurrently."""
    mla_mixers = [
        layer.self_attn
        for layer in llm.model.layers
        if not getattr(layer, "is_kda", True) and _has_weights(layer)
    ]
    mla_kv_b_mixers = {id(mixer.kv_b_proj.weight): mixer for mixer in mla_mixers}
    mla_fused_a_mixers = {id(mixer.kv_a_proj_with_mqa.weight): mixer for mixer in mla_mixers}
    mla_head_shard_linears = {}
    for mixer in mla_mixers:
        mla_head_shard_linears[id(mixer.q_b_proj.weight)] = mixer.q_b_proj
        mla_head_shard_linears[id(mixer.o_proj.weight)] = mixer.o_proj
        g_proj = getattr(mixer, "g_proj", None)
        if g_proj is not None:
            mla_head_shard_linears[id(g_proj.weight)] = g_proj

    device = next(llm.parameters()).device
    model_tp_rank = llm.model_config.mapping.tp_rank

    # Each output-channel shard includes all the input channels of its dot products.
    tray_rows = {}
    for layer in llm.model.layers:
        if not _has_weights(layer):
            continue
        kda = getattr(layer, "linear_attn", None)
        if kda is not None:
            kda.invalidate_decode_weights()
        if getattr(kda, "_tray_mapping", None) is not None:
            rank = kda._tray_mapping.tp_rank % GROUP_SIZE
            for i, proj in enumerate((kda.q_proj, kda.k_proj, kda.v_proj, kda.g_proj)):
                for param in (proj.weight, proj.weight_scale):
                    tray_rows[id(param)] = (
                        kda.proj_size,
                        slice(None) if i == rank else slice(0, 0),
                    )
            if kda.o_proj.weight.shape[0] != kda.hidden_size:
                width = kda.hidden_size // GROUP_SIZE
                for param in (kda.o_proj.weight, kda.o_proj.weight_scale):
                    tray_rows[id(param)] = (
                        kda.hidden_size,
                        slice(rank * width, (rank + 1) * width),
                    )
        inter = getattr(layer, "_tray_dense_width", 0)
        if inter:
            tray = TrayWeights.get(llm.model_config.mapping, llm.model_config.extra_attrs)
            layer.mlp.prepare(tray, layer.hidden_size, inter)
            rank = model_tp_rank % GROUP_SIZE
            down_rows = layer.hidden_size // GROUP_SIZE
            tray_rows[id(layer.mlp.down_proj.weight)] = (
                layer.hidden_size,
                slice(rank * down_rows, (rank + 1) * down_rows),
            )
            # The four consecutive stripes of the fused [gate | up] operand each
            # cover half of exactly one checkpoint matrix.
            half = inter // 2
            tray_rows[id(layer.mlp.gate_up_proj.weight)] = (
                inter,
                slice(rank % 2 * half, (rank % 2 + 1) * half),
            )

    def load_param(name: str, param: torch.nn.Parameter) -> None:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        if param.dtype == torch.float8_e4m3fn:
            projection = llm.get_submodule(name.rpartition(".")[0])
            if isinstance(projection, K31Mxfp8Linear):
                projection.invalidate_weights()
        shard = tray_rows.get(id(param))
        if name == "model.embed_tokens.weight" and isinstance(
            llm.model.embed_tokens, HostEmbedding
        ):
            llm.model.embed_tokens.load(_read_trunk(weights, name_map[name], param.dtype))
            return
        if shard is not None:
            rows, owned = shard
            fused = name.endswith(_GATE_UP_FUSED_SUFFIXES)
            key = (
                _gate_up_ckpt_keys(name_map[name])[model_tp_rank % GROUP_SIZE // 2]
                if fused
                else name_map[name]
            )
            param.data.copy_(
                _read_trunk(weights, key, param.dtype, shard=((rows, param.shape[1]), owned))
            )
            return
        if name.endswith(_GATE_UP_FUSED_SUFFIXES):
            gate_key, up_key = _gate_up_ckpt_keys(name_map[name])
            inter = param.shape[0] // 2
            gate_full = _read_trunk(weights, gate_key, param.dtype)
            tp = gate_full.shape[0] // inter
            rk = model_tp_rank % tp
            gate = tp_shard(gate_full, tp, rk, 0, param.device)
            up = tp_shard(_read_trunk(weights, up_key, param.dtype), tp, rk, 0, param.device)
            if gate.shape != (inter, param.shape[1]) or up.shape != gate.shape:
                raise ValueError(
                    f"{name}: checkpoint gate/up shapes "
                    f"{tuple(gate.shape)} / {tuple(up.shape)} do not "
                    f"concat to param shape {tuple(param.shape)}"
                )
            param.data[:inter].copy_(gate.to(param.dtype))
            param.data[inter:].copy_(up.to(param.dtype))
            return
        src = _read_trunk(weights, name_map[name], param.dtype)
        fused_a = mla_fused_a_mixers.get(id(param))
        if fused_a is not None:
            q_key = name_map[name].replace("kv_a_proj_with_mqa.weight", "q_a_proj.weight")
            q_weight = _read_trunk(weights, q_key, param.dtype)
            if q_weight.shape != (fused_a.q_lora_rank, fused_a.hidden_size) or src.shape != (
                fused_a.kv_lora_rank + fused_a.qk_rope_head_dim,
                fused_a.hidden_size,
            ):
                raise ValueError(f"{name}: checkpoint Q-A/KV-A shapes do not match MLA dimensions")
            src = torch.cat((q_weight, src), dim=0)
        if name == "lm_head.weight":
            llm.lm_head.load_weights(weights=[{"weight": src}])
            return
        mla_mixer = mla_kv_b_mixers.get(id(param))
        if mla_mixer is not None:
            h = mla_mixer.num_heads_tp
            n = mla_mixer.qk_nope_head_dim
            v = mla_mixer.v_head_dim
            kv = mla_mixer.kv_lora_rank
            local = mla_mixer.kv_b_proj.load_shard(src, device=param.device).view(h, n + v, kv)
            k_weight, v_weight = local.split([n, v], dim=1)
            param.data.copy_(
                torch.cat(
                    [
                        k_weight.reshape(h * n, kv),
                        v_weight.reshape(h * v, kv),
                    ],
                    dim=0,
                ).to(param.dtype)
            )
            mla_mixer.k_b_proj_trans.data.copy_(k_weight.transpose(1, 2))
            v_weight = param[h * n :].view(h, v, kv)
            mla_mixer.v_b_proj = nn.Parameter(v_weight, requires_grad=False)
            return
        if name.endswith(".A_log") and src.numel() != param.numel():
            assert src.numel() > param.numel(), (name, src.shape)
            tail = src[param.numel() :]
            if tail.abs().max().item() != 0.0:
                raise ValueError(
                    f"{name}: expected zero padding beyond "
                    f"{param.numel()} entries, got nonzero tail"
                )
            src = src[: param.numel()]
        src = _shard_head_major_param(
            name,
            src,
            param,
            model_tp_rank=model_tp_rank,
        )
        if src.shape != param.shape:
            mla_sharded_linear = mla_head_shard_linears.get(id(param))
            if mla_sharded_linear is not None:
                shard = mla_sharded_linear.load_shard(src, device=param.device)
                if shard.shape != param.shape:
                    raise ValueError(
                        f"{name}: MLA shard shape {tuple(shard.shape)} does "
                        f"not match param shape {tuple(param.shape)}"
                    )
                param.data.copy_(shard.to(param.dtype))
                return
            raise ValueError(
                f"{name}: shard/pad result {tuple(src.shape)} != param shape {tuple(param.shape)}"
            )
        param.data.copy_(src.to(param.dtype))

    param_jobs = [(name, params[name]) for name in name_map]
    run_in_threads(load_param, param_jobs, num_workers=8)

    logger.info(
        f"Kimi K3.1: loaded {len(mla_mixers)} MLA KV-B projections in grouped runtime layout"
    )
    return len(param_jobs)


def _finalize_weight_load(llm, num_params: int, num_moe_layers: int) -> None:
    """Finalize KDA fused weights, MXFP8/BF16 shared experts, MegaMoE state, and MLA projections."""
    shared_tables: dict = {}
    for layer in llm.model.layers:
        if not _has_weights(layer):
            continue
        if getattr(layer, "block_sparse_moe", None) is not None:
            shared = layer.block_sparse_moe.shared_experts
            if isinstance(shared, ContextSharedMLP):
                shared.prepare(shared_tables)
            else:
                finalize_shared = getattr(shared, "finalize_weights", None)
                if finalize_shared is not None:
                    finalize_shared()
            cache_derived = getattr(
                layer.block_sparse_moe.routed_experts, "cache_derived_state", None
            )
            if cache_derived is not None:
                cache_derived()
        if getattr(layer, "is_kda", False):
            layer.linear_attn.finalize_decode_weights()
        elif getattr(layer, "self_attn", None) is not None:
            pack_dsa_hidden_projection(layer.self_attn)
    logger.info(
        f"Kimi K3.1: loaded {num_params} parameters and expert slices of {num_moe_layers} layers"
    )


def _load_expert_slices(
    llm, weights: Mapping[str, Any], expert_jobs: List[Tuple[nn.Module, str]]
) -> None:
    """Load GPU slots (and publish online-EPLB host weights via the DEP base loader), then zero
    any zero-EPLB padded slots.
    """
    _load_expert_slices_base(llm, weights, expert_jobs)
    for moe, _ in expert_jobs:
        experts = moe.routed_experts
        if (
            experts.layer_load_balancer is None
            and experts.expert_size_per_partition < experts.slots_per_rank
        ):
            for plane in experts.parameters(recurse=False):
                plane.detach()[experts.expert_size_per_partition :].zero_()


def load_text_model(llm, weights: Mapping[str, Any]) -> None:
    """Load the BF16/MXFP8 text trunk and NVFP4 MegaMoE routed experts into ``llm``."""
    safe_weights = _ZeroDSafeWeights(weights)
    prefix = "language_model." if any(k.startswith("language_model.") for k in safe_weights) else ""
    params = trunk_parameters(llm)
    name_map, expected_keys, expert_jobs = checkpoint_name_plan(llm, prefix)

    _validate_checkpoint_keys(llm, safe_weights, expected_keys, prefix)
    num_params = _load_trunk_params(llm, safe_weights, params, name_map)
    _load_expert_slices(llm, safe_weights, expert_jobs)
    _finalize_weight_load(llm, num_params, len(expert_jobs))
    tray = llm.model_config.extra_attrs.get("kimi_k31_nvfp4_tray_weights")
    if tray is not None:
        tray.ready()
    device = next(llm.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        if (llm.model_config.mapping.has_pp() and disagg_role() == "context") or isinstance(
            getattr(llm.model, "embed_tokens", None), HostEmbedding
        ):
            # The expert reader's pinned shard buffers are only needed while loading.
            torch.accelerator.memory.empty_host_cache()


def load(model, weights: Mapping[str, Any]) -> None:
    """Load the checkpoint into ``model``: MoonViT vision tower (if enabled), then text model."""
    lang, vision, unknown = split_keys(weights.keys())
    if unknown:
        unknown.sort()
        raise ValueError(
            f"Kimi K3.1 checkpoint: {len(unknown)} key(s) are neither language-model "
            f"({LANG_PREFIX}*) nor vision ({', '.join(p + '*' for p in VISION_PREFIXES)}) "
            f"weights, first {unknown[:5]}"
        )
    if not lang:
        raise ValueError(f"Kimi K3.1 checkpoint: no {LANG_PREFIX}* keys")

    if model._skip_mm_encoder:
        if vision:
            logger.info(
                f"Kimi K3.1: skipping {len(vision)} vision tower / projector weights "
                "because local image encoding is disabled."
            )
    else:
        if model.mm_encoder is None:
            from .modeling import build_vision_tower

            model.mm_encoder = build_vision_tower(
                model._vlm_pretrained_config, getattr(weights, "checkpoint_dir", None)
            )
        if not model.mm_encoder.load_weights(weights):
            logger.warning(
                "Kimi K3.1: the checkpoint has no vision tower weights for local image prefill."
            )
            model.mm_encoder = None

    load_text_model(model.llm, strip_prefix(weights, LANG_PREFIX))


__all__ = [
    "CheckpointWeights",
    "EXPERT_CKPT_SPECS",
    "ExpertCkptSpec",
    "LANG_PREFIX",
    "PROJECTOR_PREFIX",
    "VISION_PREFIXES",
    "VISION_TOWER_PREFIX",
    "_ZeroDSafeWeights",
    "_finalize_weight_load",
    "_load_expert_slices",
    "_load_trunk_params",
    "_validate_checkpoint_keys",
    "checkpoint_name_plan",
    "expert_ckpt_spec",
    "load",
    "load_text_model",
    "read_safetensors_slices",
    "run_in_threads",
    "split_keys",
    "strip_prefix",
    "tp_shard",
    "trunk_parameters",
]
