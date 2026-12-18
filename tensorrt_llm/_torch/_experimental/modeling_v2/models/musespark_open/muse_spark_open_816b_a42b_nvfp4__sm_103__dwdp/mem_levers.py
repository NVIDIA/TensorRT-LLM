# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gen levers that give a gen rank's memory back to the KV cache (``gen_levers``; each on only when named).

* ``free_stale_attn_scales`` (construct): every layer's ``self_attn.qkv_proj`` / ``o_proj`` is built with the
  checkpoint's global NVFP4 quant config, so its NVFP4 ``create_weights`` registers a uint8 block-scale
  ``weight_scale`` (1 byte per 16 weights: 0.545 + 0.242 GiB over 62 layers); the checkpoint then excludes
  ``self_attn`` (``modeling_utils.apply_quant_config_exclude_modules``) and the module re-creates only a BF16
  ``weight`` (``UnquantizedLinearMethod``), whose ``apply`` never reads ``weight_scale``. The stale block scale is
  unregistered (set to None) on every ``Linear`` whose quant method is unquantized and whose ``weight_scale`` is a
  1-byte tensor; the FP32 scalars beside it (``kv_scales`` etc.: the FP8 KV cache reads ``kv_scales``) are kept.
  No arithmetic changes.
* ``vocab_parallel_embed`` (load): ``kernels/vocab_parallel_embed`` -- the token table's vocab shard per rank in
  MNNVL memory, read in place; bitwise (a copy).

The load installers are collectives over the TP group, called on every rank at the same point (after the target's
load-hook fast paths); the drafter takes the target's modules by reference afterwards
(``load_weights_from_target_model``), and references it already holds are re-pointed here.
"""

from __future__ import annotations

import gc
from typing import Any, Dict, List, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

GIB = float(2**30)


def _mapping(shell: Any) -> Any:
    lm = getattr(shell, "llm", shell)
    config = getattr(lm, "model_config", None) or getattr(shell, "model_config", None)
    return getattr(config, "mapping", None), config


def _nbytes(t: Any) -> int:
    if not isinstance(t, torch.Tensor) or t.device.type == "meta":
        return 0
    return t.numel() * t.element_size()


# ---- free_stale_attn_scales -------------------------------------------------------------------------------------
def stale_attn_scale_modules(text_model: Any):
    """``(name, Linear)`` of every unquantized ``Linear`` under ``text_model`` that still carries a 1-byte
    ``weight_scale`` (construction facts: the quant method's class, the parameter's dtype)."""
    from tensorrt_llm._torch.modules.linear import Linear

    found = []
    for name, module in text_model.named_modules():
        if not isinstance(module, Linear):
            continue
        if type(getattr(module, "quant_method", None)).__name__ != "UnquantizedLinearMethod":
            continue
        scale = module._parameters.get("weight_scale", None)
        if scale is None or scale.element_size() != 1:
            continue
        found.append((name, module))
    return found


def free_stale_attn_scales(text_model: Any) -> Dict[str, Any]:
    """Unregister the stale 1-byte ``weight_scale`` of every unquantized ``Linear`` (see the module docstring).

    Returns ``{"modules": n, "bytes": freed device bytes}``. Idempotent (a second call finds none)."""
    found = stale_attn_scale_modules(text_model)
    freed = 0
    devices = set()
    for _, module in found:
        scale = module._parameters["weight_scale"]
        freed += _nbytes(scale)
        if scale.device.type == "cuda":
            devices.add(scale.device)
        module.register_parameter("weight_scale", None)
        del scale
    count = len(found)
    del found
    if devices:
        gc.collect()
        for device in devices:
            torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return {"modules": count, "bytes": freed}


# ---- shared module swap ------------------------------------------------------------------------------------------
def _repoint(lm: Any, old: Any, new: Any, attrs) -> list:
    """Point every ``attrs`` path of ``lm`` that holds ``old`` at ``new``; the paths re-pointed."""
    done = []
    for path in attrs:
        owner = lm
        parts = path.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part, None)
            if owner is None:
                break
        if owner is not None and getattr(owner, parts[-1], None) is old:
            setattr(owner, parts[-1], new)
            done.append(path)
    return done


_EMBED_PATHS = (
    "model.embed_tokens",
    "draft_model.draft_model_full.model.embed_tokens",
    "draft_model.model.embed_tokens",
)
_HEAD_PATHS = ("lm_head", "draft_model.lm_head", "draft_model.draft_model_full.lm_head")


def _storage_key(t: torch.Tensor):
    try:
        st = t.untyped_storage()
        return st.data_ptr(), st.nbytes()
    except Exception:  # noqa: BLE001 -- a tensor without a storage (meta, sparse, a subclass)
        return None


def _module_paths(root: Any, limit: int = 50_000) -> Dict[int, List[str]]:
    """``id(module) -> [paths]`` under ``root``, every path a module is reachable by (shared modules included); a module
    that is its own ancestor is not descended into again (no recursion)."""
    paths: Dict[int, List[str]] = {}
    stack = [(root, "", frozenset())]
    while stack and sum(len(v) for v in paths.values()) < limit:
        module, path, ancestors = stack.pop()
        if not isinstance(module, torch.nn.Module) or id(module) in ancestors:
            continue
        paths.setdefault(id(module), []).append(path or "<root>")
        inner = ancestors | {id(module)}
        for name, child in module._modules.items():
            if child is not None:
                stack.append((child, f"{path}.{name}" if path else name, inner))
    return paths


def _tensor_paths(
    root: Any, device: torch.device
) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
    """``(storage ptr -> parameter / buffer / tensor-attribute paths, id(module) -> module paths)`` under ``root``."""
    mpaths = _module_paths(root) if isinstance(root, torch.nn.Module) else {}
    modules = {}
    if isinstance(root, torch.nn.Module):
        stack, seen = [root], set()
        while stack:
            m = stack.pop()
            if id(m) in seen or not isinstance(m, torch.nn.Module):
                continue
            seen.add(id(m))
            modules[id(m)] = m
            stack.extend(c for c in m._modules.values() if c is not None)
    names: Dict[int, List[str]] = {}
    for mid, m in modules.items():
        items = list(m._parameters.items()) + list(m._buffers.items())
        items += [
            (k, v)
            for k, v in vars(m).items()
            if issubclass(type(v), torch.Tensor) and k not in ("_parameters", "_buffers")
        ]
        for attr, t in items:
            if isinstance(t, torch.Tensor) and t.device == device:
                key = _storage_key(t)
                if key is not None:
                    for mp in mpaths.get(mid, ["?"])[:4]:
                        names.setdefault(key[0], []).append(
                            f"{mp}.{attr}" if mp != "<root>" else attr
                        )
    return names, mpaths


def _release(device: torch.device, before: Optional[int] = None) -> int:
    """Bytes the allocator gave back since ``before`` (``memory_allocated`` sampled BEFORE the last references were
    dropped: a ``del`` frees at once, so sampling after it reads 0)."""
    torch.cuda.synchronize(device)
    if before is None:
        before = torch.cuda.memory_allocated(device)
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return before - torch.cuda.memory_allocated(device)


# ---- free_replaced_drafter_head -----------------------------------------------------------------------------------
def record_drafter_head(shell: Any) -> bool:
    """``free_replaced_drafter_head``, load stage: remember the DFlash drafter's own ``lm_head`` (module and, strongly,
    its weight's storage) before ``load_weights_from_target_model`` replaces it by the target's. True when recorded
    now."""
    import weakref

    if getattr(shell, "_d8_drafter_own_head", None) is not None:
        return False
    lm = getattr(shell, "llm", shell)
    full = getattr(getattr(lm, "draft_model", None), "draft_model_full", None)
    head = getattr(full, "lm_head", None)
    if head is None or head is getattr(lm, "lm_head", None):
        return False
    weight = getattr(head, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.device.type != "cuda":
        return False
    key = _storage_key(weight)
    if key is None:
        return False
    # the storage itself, held strongly until the post stage: a Parameter that dies while an alias on the same storage
    # lives must not read as "released"
    shell._d8_drafter_own_head = (
        weakref.ref(head),
        weight.untyped_storage(),
        key,
        tuple(weight.shape),
        weight.device,
    )
    return True


def _default_pool_block(device: torch.device, addr: int) -> Optional[bool]:
    """Whether ``addr`` starts an active block of the default caching-allocator pool (True), of another pool -- a
    virtual-memory / sleep or GMS pool -- (False), or no active block (None)."""
    try:
        snap = torch.cuda.memory._snapshot()
        segments = snap["segments"] if isinstance(snap, dict) else snap
    except Exception:  # noqa: BLE001
        segments = torch.cuda.memory_snapshot()
    for seg in segments:
        if seg.get("device", device.index) != device.index:
            continue
        for blk in seg.get("blocks", []):
            if blk.get("address") == addr and blk.get("state") in (
                "active_allocated",
                "active_pending_free",
            ):
                return tuple(seg.get("segment_pool_id", (0, 0)) or (0, 0)) == (0, 0)
    return None


def free_replaced_drafter_head(shell: Any) -> Optional[int]:
    """``free_replaced_drafter_head``, post-load stage: release the storage of the drafter's own ``lm_head`` once the
    drafter shares the target's head, no module path of ``shell`` refers to that storage, and the storage is a block of
    the default caching-allocator pool (not a virtual-memory / GMS pool). Measured: 3.083 GiB still
    allocated at the KV-estimation forward, held only by loader state. The storage is resized to 0, so a stale use
    fails loudly instead of reading freed memory. Returns the bytes released, or None when nothing was freed (reason
    logged). Rank-local; no collective."""
    tag = f"{_dispatch.TAG} dep8 gen lever free_replaced_drafter_head"
    if getattr(shell, "_d8_drafter_head_done", False):
        return None
    shell._d8_drafter_head_done = True
    rec = getattr(shell, "_d8_drafter_own_head", None)
    if rec is None:
        logger.info(
            f"{tag}: nothing recorded at the load stage (no own drafter head there, or a load path without "
            "load_weights, e.g. GMS-RO / dummy): nothing to release"
        )
        return None
    shell._d8_drafter_own_head = None  # drop the strong storage reference whatever happens below
    head_ref, storage, key, shape, device = rec
    lm = getattr(shell, "llm", shell)
    full = getattr(getattr(lm, "draft_model", None), "draft_model_full", None)
    if full is not None and getattr(full, "lm_head", None) is head_ref():
        logger.warning(f"{tag}: the drafter still uses its own lm_head {shape}; kept")
        return None
    names, _ = _tensor_paths(shell, device)
    if key[0] in names:
        logger.warning(
            f"{tag}: the drafter's replaced lm_head {shape} is still referenced by "
            f"{names[key[0]][:4]}; kept"
        )
        return None
    pool = _default_pool_block(device, key[0])
    if pool is not True:
        logger.warning(
            f"{tag}: the replaced lm_head's storage is "
            + (
                "not an active allocator block"
                if pool is None
                else "in a non-default allocator pool (virtual memory / GMS)"
            )
            + "; kept"
        )
        return None
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    try:
        storage.resize_(0)
    except RuntimeError as error:  # a storage the allocator does not own (not resizable)
        logger.warning(f"{tag}: cannot release the replaced lm_head's storage ({error}); kept")
        return None
    del storage
    released = _release(device, before)
    logger.info(
        f"{tag} installed: the drafter's own lm_head {shape} ({key[1] / GIB:.3f} GiB), "
        f"replaced by the target's "
        f"head and referenced by no module, released at the post-load walk (torch allocation "
        f"-{released / 2**20:.1f} MiB)"
    )
    return released


# ---- vocab_parallel_embed ----------------------------------------------------------------------------------------
def install_vocab_parallel_embed(shell: Any) -> Optional[Dict[str, Any]]:
    """Replace the loaded full token table by the rank's vocab shard (collective; idempotent)."""
    from .kernels.vocab_parallel_embed import embed as _embed

    lm = getattr(shell, "llm", shell)
    full = lm.model.embed_tokens
    if getattr(full, "dep8_vocab_parallel_embed", False):
        return None
    mapping, config = _mapping(shell)
    refused = _dispatch.agreed_refusal(mapping, _embed.refusal(full, config))
    if refused is not None:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever vocab_parallel_embed cannot serve: {refused}"
        )
    weight = full.weight
    device = weight.device
    new = _embed.Dep8VocabParallelEmbedding(
        int(weight.shape[0]), int(weight.shape[1]), weight.dtype, mapping, device
    )
    new.load_shard(weight)
    full_bytes = _nbytes(weight)
    paths = _repoint(lm, full, new, _EMBED_PATHS)
    before = torch.cuda.memory_allocated(device)
    del full, weight
    released = _release(device, before)
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever vocab_parallel_embed installed: vocab rows [{new.vocab_start}, "
        f"{new.vocab_start + new.vocab_per_rank}) of {new.num_embeddings} on rank {new.me}/{new.tp} in MNNVL memory "
        f"({new.shard_bytes / 2**20:.1f} MiB/rank), read in place; re-pointed {paths}; the full table "
        f"({full_bytes / 2**20:.1f} MiB) released (torch allocation -{released / 2**20:.1f} MiB)"
    )
    return {
        "full_bytes": full_bytes,
        "released": released,
        "shard_bytes": new.shard_bytes,
        "paths": paths,
    }
