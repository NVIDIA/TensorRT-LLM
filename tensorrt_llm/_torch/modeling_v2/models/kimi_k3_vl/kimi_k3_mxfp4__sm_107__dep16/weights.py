# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight loading of the Kimi K3 MXFP4 dep16 ModelCore.

The checkpoint is the vision-language model's (Moonshot's safetensors as published). Its keys split three ways:

* ``language_model.*`` goes to the text model loader (:func:`load_text_model`) without the prefix. That loader
  streams the routed experts and keeps this rank's whole experts (MoE EP), packs them for the routed-expert kernels,
  keeps the KDA ``A_log`` / ``dt_bias`` in FP32, splits the MLA KV-B projection into its runtime layout, and checks
  its key coverage: every expected key must be present, and another key is reported unless it is another rank's
  routed expert or belongs to a layer the model does not hold.
* ``vision_tower.*`` and ``mm_projector.*`` are never read: the ModelCore is text only.
* Any other key fails the load, naming it.

Every value is a lazy safetensors slice of the mapped checkpoint file; the loaders read only this rank's part. The
derived weights of the KDA layers, the MLA and the MoE are built by their ``post_load_weights``, which the engine
calls on every module after the load (also after a dummy load).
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

from .ops.moe.mxfp4_expert_pack import load_packed_mxfp4_expert

#: Threads of the per-expert loader.
_EXPERT_LOAD_THREADS = 4

LANG_PREFIX = "language_model."
#: Key prefixes of the vision tower's checkpoint weights, which this ModelCore does not read.
VISION_PREFIXES = ("vision_tower.", "mm_projector.")


class CheckpointWeights(dict):
    """Checkpoint name -> tensor (or lazy safetensors slice) for one load.

    ``checkpoint_dir`` is the directory the entries were read from: the routed-expert loader re-opens its shard files
    there. ``checkpoint_prefix`` is the prefix :func:`strip_prefix` removed from the names.
    """

    checkpoint_dir: Optional[str] = None
    checkpoint_prefix: str = ""


def strip_prefix(weights: Mapping[str, Any], prefix: str) -> CheckpointWeights:
    """The entries of ``weights`` whose name starts with ``prefix``, in their order, named without the prefix."""
    out = CheckpointWeights(
        (name[len(prefix) :], value) for name, value in weights.items() if name.startswith(prefix)
    )
    out.checkpoint_prefix = prefix
    checkpoint_dir = getattr(weights, "checkpoint_dir", None)
    if checkpoint_dir is not None:
        out.checkpoint_dir = checkpoint_dir
    return out


def _brief(value: Any, depth: int = 0) -> str:
    """A short description of a job argument for the failure log."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return repr(value)
    if isinstance(value, (tuple, list, set, frozenset)) and depth < 2:
        items = list(value)
        shown = ", ".join(_brief(item, depth + 1) for item in items[:4])
        return f"({shown}{', ...' if len(items) > 4 else ''})"
    return type(value).__name__


def run_in_threads(func: Callable[..., Any], jobs: Iterable[tuple], num_workers: int) -> None:
    """Call ``func(*job)`` for every job on ``num_workers`` threads; the first failure is logged and re-raised."""
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(func, *job): job for job in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception:
                logger.error(f"{func.__name__} failed on job {_brief(futures[future])}")
                raise


def split_keys(keys) -> Tuple[List[str], List[str], List[str]]:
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


def load(model, weights) -> None:
    """Load the checkpoint's text model into ``model.llm``."""
    lang, vision, unknown = split_keys(weights.keys())
    if unknown:
        unknown.sort()
        raise ValueError(
            f"Kimi K3 checkpoint: {len(unknown)} key(s) are neither language-model "
            f"({LANG_PREFIX}*) nor vision ({', '.join(p + '*' for p in VISION_PREFIXES)}) "
            f"weights, first {unknown[:5]}"
        )
    if not lang:
        raise ValueError(f"Kimi K3 checkpoint: no {LANG_PREFIX}* keys")
    if vision:
        logger.info(f"Kimi K3: {len(vision)} vision tower / projector weights are not read")
    load_text_model(model.llm, strip_prefix(weights, LANG_PREFIX))


#: The MLA K / V absorption weights, derived from KV-B by the loader.
_MLA_DERIVED_PARAM_SUFFIXES = (
    ".self_attn.mixer.k_b_proj_trans",
    ".self_attn.mixer.v_b_proj",
)
# The dense and shared-expert MLPs hold one fused [gate | up] parameter; the checkpoint stores gate_proj and up_proj.
_GATE_UP_FUSED_SUFFIX = ".gate_up_proj.weight"


def _gate_up_ckpt_keys(fused_key: str) -> Tuple[str, str]:
    """Checkpoint ``(gate_proj, up_proj)`` keys whose row concatenation is the fused ``gate_up_proj`` parameter."""
    return (
        fused_key.replace(_GATE_UP_FUSED_SUFFIX, ".gate_proj.weight"),
        fused_key.replace(_GATE_UP_FUSED_SUFFIX, ".up_proj.weight"),
    )


def _has_weights(module: nn.Module) -> bool:
    """False once ``modeling_utils.remove_weights()`` has stripped a module (layer-wise benchmarks)."""
    return not getattr(module, "_weights_removed", False)


def _load_packed_mxfp4_expert(
    experts,
    base,
    ckpt_expert_idx,
    slot_expert_idx,
    local_slot_id,
    get_tensor,
) -> None:
    """Pack checkpoint expert ``ckpt_expert_idx`` into local slot ``local_slot_id`` of the routed experts
    (``slot_expert_idx``: the expert id the slot serves)."""
    if slot_expert_idx != experts.initial_local_expert_ids[local_slot_id]:
        raise ValueError(
            f"local slot {local_slot_id} expects global expert "
            f"{experts.initial_local_expert_ids[local_slot_id]}, got {slot_expert_idx}."
        )
    prefix = f"{base}.{ckpt_expert_idx}"
    load_packed_mxfp4_expert(
        experts.w3_w1_weight,
        experts.w3_w1_weight_scale,
        experts.w2_weight,
        experts.w2_weight_scale,
        local_slot_id,
        experts._packed_mxfp4_loaded_slots,
        intermediate_size=experts.intermediate_size,
        moe_tp_size=experts.tp_size,
        moe_tp_rank=experts.tp_rank,
        w1_weight=get_tensor(f"{prefix}.w1.weight_packed"),
        w1_weight_scale=get_tensor(f"{prefix}.w1.weight_scale"),
        w2_weight=get_tensor(f"{prefix}.w2.weight_packed"),
        w2_weight_scale=get_tensor(f"{prefix}.w2.weight_scale"),
        w3_weight=get_tensor(f"{prefix}.w3.weight_packed"),
        w3_weight_scale=get_tensor(f"{prefix}.w3.weight_scale"),
    )


class ExpertCkptSpec(NamedTuple):
    """How one routed-expert quantization is spelled and loaded."""

    # Per-``w{1,2,3}`` checkpoint tensor suffixes; every combination is required.
    kinds: Tuple[str, ...]
    loader: Callable[..., None]
    # Set of filled slots the loader maintains, checked after the load.
    loaded_slots_attr: str


# The MXFP4 checkpoint's routed experts (``mxfp4-pack-quantized``), served as W4A8_MXFP4_MXFP8.
EXPERT_CKPT_SPECS = {
    QuantAlgo.W4A8_MXFP4_MXFP8: ExpertCkptSpec(
        kinds=("weight_packed", "weight_scale"),
        loader=_load_packed_mxfp4_expert,
        loaded_slots_attr="_packed_mxfp4_loaded_slots",
    ),
}


def expert_ckpt_spec(quant_algo: Optional[QuantAlgo]) -> ExpertCkptSpec:
    spec = EXPERT_CKPT_SPECS.get(quant_algo)
    if spec is None:
        raise NotImplementedError(
            f"Kimi K3 routed experts are quantized as {quant_algo}, for which no per-expert checkpoint layout is "
            f"known. Supported: {sorted(a.name for a in EXPERT_CKPT_SPECS)}."
        )
    return spec


def _materialize(value) -> torch.Tensor:
    """Materialize a (possibly lazy safetensors slice) weight value."""
    if isinstance(value, torch.Tensor):
        return value
    return value[:]


def _read_unquantized(weights, ckpt_key: str) -> torch.Tensor:
    """Read trunk tensor ``ckpt_key``; an FP8 tensor fails the load rather than being cast without its scale."""
    src = _materialize(weights[ckpt_key])
    if src.dtype == torch.float8_e4m3fn:
        raise ValueError(
            f"Kimi K3: {ckpt_key} is FP8 E4M3; the ModelCore loads BF16 attention / MLP / LM head"
        )
    return src


_SAFETENSORS_DTYPES = {
    "U8": torch.uint8,
    "I8": torch.int8,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
}


def read_safetensors_slices(
    path: str, names: Iterable[str], get_buffer: Callable[[int], torch.Tensor]
) -> Optional[Dict[str, torch.Tensor]]:
    """Read the named tensors of one safetensors file with a few large preadv calls.

    The tensors' byte ranges are merged across gaps under 1 MiB and read into the uint8 tensor ``get_buffer(nbytes)``
    returns. The result maps every name found in the file to a view of that buffer, valid until the buffer is reused.
    Each range starts at a buffer offset congruent to its file offset mod 64, so the views keep the file's alignment.
    Returns None when a requested tensor has a dtype this reader does not map or the file ends early.
    """
    with open(path, "rb") as fh:
        header_len = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(header_len))
    data_start = 8 + header_len
    entries = []
    for name in names:
        meta = header.get(name)
        if meta is None:
            continue
        dtype = _SAFETENSORS_DTYPES.get(meta["dtype"])
        if dtype is None:
            return None
        start, end = meta["data_offsets"]
        entries.append((start, end, name, dtype, meta["shape"]))
    entries.sort()
    ranges = []
    for start, end, *_ in entries:
        if ranges and start - ranges[-1][1] < (1 << 20):
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end])
    placements = []
    buf_size = 0
    for start, end in ranges:
        buf_off = (buf_size + 63) // 64 * 64 + start % 64
        placements.append(buf_off)
        buf_size = buf_off + end - start
    buf = get_buffer(buf_size)
    view = memoryview(buf.numpy())
    fd = os.open(path, os.O_RDONLY)
    try:
        for (start, end), buf_off in zip(ranges, placements):
            done = 0
            while done < end - start:
                got = os.preadv(
                    fd,
                    [view[buf_off + done : buf_off + end - start]],
                    data_start + start + done,
                )
                if got <= 0:
                    return None
                done += got
    finally:
        os.close(fd)
    tensors = {}
    range_idx = 0
    for start, end, name, dtype, shape in entries:
        while end > ranges[range_idx][1]:
            range_idx += 1
        buf_off = placements[range_idx] + start - ranges[range_idx][0]
        tensors[name] = buf[buf_off : buf_off + end - start].view(dtype).view(shape)
    return tensors


def trunk_parameters(llm) -> Dict[str, torch.nn.Parameter]:
    """Named parameters the checkpoint fills one to one (the MLA K / V absorption weights are derived from KV-B)."""
    return {
        name: param
        for name, param in llm.named_parameters()
        if not name.endswith(_MLA_DERIVED_PARAM_SUFFIXES)
    }


def checkpoint_name_plan(
    llm, prefix: str
) -> Tuple[Dict[str, str], Set[str], List[Tuple[nn.Module, str]]]:
    """Return ``(name_map, expected_keys, expert_jobs)``.

    ``name_map`` maps every model parameter name to its checkpoint key (for a fused ``gate_up_proj`` the key is
    virtual; ``_gate_up_ckpt_keys`` gives the two real ones); ``expected_keys`` also covers the rank-local per-expert
    MXFP4 tensors and each MLA layer's ``q_a_proj``; ``expert_jobs`` lists ``(moe_module, key_base)`` of the
    routed-expert slots. It touches no tensor data.
    """
    params = trunk_parameters(llm)
    expected_keys = set()
    name_map: Dict[str, str] = {}
    for name in params:
        # The routed experts hold their weights in the runner layout, packed per expert slot below.
        if ".routed_experts." in name:
            continue
        if name == "lm_head.weight":
            ckpt_key = prefix + "lm_head.weight"
        elif ".linear_attn." in name:
            ckpt_key = prefix + name.replace(".linear_attn.", ".self_attn.")
        else:
            # The checkpoint has no ``mixer`` scope under ``self_attn``.
            ckpt_key = prefix + name.replace(".self_attn.mixer.", ".self_attn.")
        name_map[name] = ckpt_key
        if name.endswith(_GATE_UP_FUSED_SUFFIX):
            expected_keys.update(_gate_up_ckpt_keys(ckpt_key))
        else:
            expected_keys.add(ckpt_key)

    expert_jobs = []
    for layer_idx, layer in enumerate(llm.model.layers):
        if not getattr(layer, "is_moe", False) or not _has_weights(layer):
            continue
        moe = layer.block_sparse_moe
        base = f"{prefix}model.layers.{layer_idx}.block_sparse_moe.experts"
        kinds = moe.expert_ckpt_spec.kinds
        for expert_idx in moe.ckpt_expert_ids:
            for w in ("w1", "w2", "w3"):
                for kind in kinds:
                    expected_keys.add(f"{base}.{expert_idx}.{w}.{kind}")
        expert_jobs.append((moe, base))
    # The MLA's q_a projection is fused into its kv_a_proj_with_mqa parameter; the trunk loader reads it with kv_a.
    for index, layer in enumerate(llm.model.layers):
        if getattr(layer, "is_kda", True) or not _has_weights(layer):
            continue
        expected_keys.add(f"{prefix}model.layers.{index}.self_attn.q_a_proj.weight")
    return name_map, expected_keys, expert_jobs


def load_text_model(llm, weights: Dict[str, torch.Tensor]) -> None:
    """Load the text model ``llm`` from its checkpoint entries (names without the ``language_model.`` prefix)."""
    prefix = "language_model." if any(k.startswith("language_model.") for k in weights) else ""
    params = trunk_parameters(llm)
    name_map, expected_keys, expert_jobs = checkpoint_name_plan(llm, prefix)

    _validate_checkpoint_keys(llm, weights, expected_keys, prefix)
    _load_trunk_params(llm, weights, params, name_map)
    _load_expert_slices(llm, weights, expert_jobs)
    logger.info(
        f"Kimi K3: loaded {len(name_map)} parameters and expert slices of {len(expert_jobs)} layers"
    )
    device = next(llm.parameters()).device
    if device.type == "cuda":
        # Lazy source mappings are load-scoped; finish nonblocking H2D work before the caller releases them.
        torch.cuda.synchronize(device)


def _validate_checkpoint_keys(
    llm, weights: Dict[str, torch.Tensor], expected_keys: Set[str], prefix: str
) -> None:
    """Every expected key must be present; another key warns unless it is another rank's routed expert or belongs to
    a layer the model does not hold."""
    ckpt_keys = set(weights.keys())
    relevant_ckpt_keys = {k for k in ckpt_keys if not k.startswith(VISION_PREFIXES)}
    missing = sorted(expected_keys - ckpt_keys)
    if missing:
        raise KeyError(
            f"Kimi K3 load_weights: {len(missing)} expected checkpoint keys are missing, e.g. {missing[:10]}"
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
            f"Kimi K3 load_weights: {len(surprising)} unmatched checkpoint keys, e.g. {surprising[:10]}"
        )


def _load_trunk_params(
    llm,
    weights: Dict[str, torch.Tensor],
    params: Dict[str, torch.nn.Parameter],
    name_map: Dict[str, str],
) -> None:
    """Load every non-expert parameter on a thread pool, with the fusions and the MLA KV-B split."""
    # The checkpoint stores every MLA KV-B head as interleaved [K | V] rows; the runtime keeps one [all K | all V]
    # parameter, so the context projects straight into the FMHA layout and the absorbed decode takes K / V views.
    mla_mixers = [
        layer.self_attn.mixer
        for layer in llm.model.layers
        if not getattr(layer, "is_kda", True) and _has_weights(layer)
    ]
    mla_kv_b_mixers = {id(mixer.kv_b_proj.weight): mixer for mixer in mla_mixers}
    mla_fused_a_mixers = {id(mixer.kv_a_proj_with_mqa.weight): mixer for mixer in mla_mixers}
    device = next(llm.parameters()).device

    def load_param(name: str, param: torch.nn.Parameter) -> None:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        if name.endswith(_GATE_UP_FUSED_SUFFIX):
            gate_key, up_key = _gate_up_ckpt_keys(name_map[name])
            inter = param.shape[0] // 2
            gate = _read_unquantized(weights, gate_key).to(param.device)
            up = _read_unquantized(weights, up_key).to(param.device)
            if gate.shape != (inter, param.shape[1]) or up.shape != gate.shape:
                raise ValueError(
                    f"{name}: checkpoint gate/up shapes {tuple(gate.shape)} / {tuple(up.shape)} do not "
                    f"concat to param shape {tuple(param.shape)}"
                )
            param.data[:inter].copy_(gate.to(param.dtype))
            param.data[inter:].copy_(up.to(param.dtype))
            return
        src = _read_unquantized(weights, name_map[name])
        fused_a = mla_fused_a_mixers.get(id(param))
        if fused_a is not None:
            q_key = name_map[name].replace("kv_a_proj_with_mqa.weight", "q_a_proj.weight")
            q_weight = _read_unquantized(weights, q_key)
            if q_weight.shape != (fused_a.q_lora_rank, fused_a.hidden_size) or src.shape != (
                fused_a.kv_lora_rank + fused_a.qk_rope_head_dim,
                fused_a.hidden_size,
            ):
                raise ValueError(f"{name}: checkpoint Q-A/KV-A shapes do not match MLA dimensions")
            src = torch.cat((q_weight, src), dim=0)
        if name == "lm_head.weight":
            # The LM head shards the full checkpoint tensor itself.
            llm.lm_head.load_weights(weights=[{"weight": src}])
            return
        mla_mixer = mla_kv_b_mixers.get(id(param))
        if mla_mixer is not None:
            h = mla_mixer.num_heads_tp
            n = mla_mixer.qk_nope_head_dim
            v = mla_mixer.v_head_dim
            kv = mla_mixer.kv_lora_rank
            local = src.to(param.device).view(h, n + v, kv)
            k_weight, v_weight = local.split([n, v], dim=1)
            param.data.copy_(
                torch.cat([k_weight.reshape(h * n, kv), v_weight.reshape(h * v, kv)], dim=0).to(
                    param.dtype
                )
            )
            mla_mixer.k_b_proj_trans.data.copy_(k_weight.transpose(1, 2))
            # The context GEMM reads the loaded V rows; the parameter wraps the view to keep its registration.
            mla_mixer.v_b_proj = nn.Parameter(param[h * n :].view(h, v, kv), requires_grad=False)
            return
        if name.endswith(".A_log") and src.numel() != param.numel():
            # The checkpoint pads A_log from [num_heads] to [head_dim]; the tail must be zeros.
            if src.numel() < param.numel():
                raise ValueError(
                    f"{name}: checkpoint {tuple(src.shape)} < param {tuple(param.shape)}"
                )
            tail = src[param.numel() :]
            if tail.abs().max().item() != 0.0:
                raise ValueError(
                    f"{name}: expected zero padding beyond {param.numel()} entries, got a nonzero tail"
                )
            src = src[: param.numel()].view(param.shape)
        if src.shape != param.shape:
            raise ValueError(
                f"{name}: checkpoint shape {tuple(src.shape)} != param shape {tuple(param.shape)}"
            )
        param.data.copy_(src.to(param.dtype))

    run_in_threads(load_param, [(name, params[name]) for name in name_map], num_workers=8)
    logger.info(f"Kimi K3: loaded {len(mla_mixers)} MLA KV-B projections in the runtime layout")


def _load_expert_slices(
    llm,
    weights: Dict[str, torch.Tensor],
    expert_jobs: List[Tuple[nn.Module, str]],
) -> None:
    """Load the rank-local MXFP4 experts of every MoE layer into the routed-expert slots, then check every slot."""
    device = next(llm.parameters()).device
    load_threads = _EXPERT_LOAD_THREADS
    load_stats = {"read_s": 0.0, "read_bytes": 0, "expert_s": 0.0, "experts": 0}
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

    def load_expert(moe: nn.Module, base: str, local_slot_id: int, expert_idx: int, get_tensor):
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
                moe, base, local_slot_id, expert_idx, lambda key: _materialize(weights[key])
            )

    # The shared lazy dict keeps every shard mapped for the whole load, and the expert slices are about 90 GB of
    # distinct pages per rank. So the rank-local expert tensors are grouped by shard file and each file is streamed
    # through a short-lived handle: open, copy, close (unmap), fadvise(DONTNEED).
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

        # This rank's byte ranges of a shard are read with large preadv calls into a per-thread pinned buffer, its
        # expert tensors served as views of it: rank 0's experts are spread over the whole shard, and copying them
        # straight out of the mapping would fault the file in page by page. Any problem falls back to the mapping.
        pread_buffers = threading.local()

        def pread_buffer(nbytes: int) -> torch.Tensor:
            buf = getattr(pread_buffers, "buf", None)
            if buf is None or buf.numel() < nbytes:
                pread_buffers.buf = None
                buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=device.type == "cuda")
                pread_buffers.buf = buf
            return buf

        def load_expert_file(file_name: str, jobs: list):
            if device.type == "cuda":
                torch.cuda.set_device(device)
            read_start = time.perf_counter()
            try:
                tensors = read_safetensors_slices(
                    os.path.join(ckpt_dir, file_name),
                    [checkpoint_key(key) for key in per_file_keys[file_name]],
                    pread_buffer,
                )
            except (OSError, ValueError, KeyError, RuntimeError):
                tensors = None
            if tensors is not None:
                with stats_lock:
                    load_stats["read_s"] += time.perf_counter() - read_start
                for moe, base, local_slot_id, expert_idx in jobs:
                    load_expert(
                        moe,
                        base,
                        local_slot_id,
                        expert_idx,
                        lambda key: tensors[checkpoint_key(key)],
                    )
                if device.type == "cuda":
                    # Copies out of the buffer may still run; the next shard overwrites it.
                    torch.cuda.current_stream(device).synchronize()
                drop_file_pages(file_name)
                return
            with safe_open(
                os.path.join(ckpt_dir, file_name), framework="pt", device="cpu"
            ) as handle:
                for moe, base, local_slot_id, expert_idx in jobs:
                    load_expert(
                        moe,
                        base,
                        local_slot_id,
                        expert_idx,
                        lambda key: handle.get_tensor(checkpoint_key(key)),
                    )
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
        if expert_jobs:
            logger.warning(
                f"Kimi K3: no safetensors index at '{index_path}': the routed experts load from the shared lazy "
                "weight dict, which keeps every shard mapped for the whole load and can exhaust host memory with "
                "several ranks per node"
            )
        run_in_threads(load_experts_from_weights, expert_jobs, num_workers=load_threads)

    for moe, _ in expert_jobs:
        spec = moe.expert_ckpt_spec
        experts = moe.routed_experts
        loaded_slots = getattr(experts, spec.loaded_slots_attr, set())
        expected_slots = set(range(experts.expert_size_per_partition))
        if loaded_slots != expected_slots:
            missing_slots = sorted(expected_slots - loaded_slots)
            raise RuntimeError(
                f"Kimi K3 expert loading did not fill every routed-expert slot; missing {missing_slots[:10]}."
            )
    logger.info(
        f"Kimi K3: expert slices: {load_stats['experts']} experts, "
        f"{load_stats['read_bytes'] / 2**30:.1f} GiB read in {load_stats['read_s']:.1f}s, "
        f"per-expert load {load_stats['expert_s']:.1f}s (thread-summed), "
        f"wall {time.perf_counter() - load_start:.1f}s, {load_threads} threads"
    )
