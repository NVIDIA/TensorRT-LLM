# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ctx lever ``dwdp_kf_moe``: the NVFP4 expert layers of a DWDP context instance run ``ops/moe/kf35p``.

The DWDP context instance is TP1 with all 256 experts after DWDP's pull. ``kf35p`` is a Kernel
Factory prefill MoE ``kf_prefill_moe35`` (routing tile 256, persistent grouped NVFP4 GEMMs,
expert tail tiles of <= 64 / 128 rows in swapped orientation), taken at 256 local experts, fed the served moe_sort
routing, and with the served CUTEDSL FC1 arithmetic.

What runs:
- every call of a relaid layer: ``moe_sort`` at tile 256, then kf35p's gather + FC1 + SwiGLU + NVFP4 + FC2;
- in place of the CUTEDSL backend's ``moe_sort`` + gather / FC1 / SwiGLU kernel + grouped FC2 chain.

Numerics: bitwise per (token, slot) row with the CUTEDSL chain at tile 256 and 128 (
5K-16K real routing, global_sf 0.02-64, final rows and FC1 h codes).

Weights:
- ``process_weights_after_loading`` of the CUTEDSL NVFP4 method is extended. After its granularity-64 [up, gate]
  interleave, the FC1 rows are relaid into kf35p's gated 32-row order and the FC2 rows into its n-shuffled
  32-row order; the block scales are unswizzled, permuted the same way and swizzled.
- This runs at load, so DWDP's MNNVL copy (setup, after load) and every peer pull carry the relaid bytes.
- An expert's accumulators do not depend on its N position, so the products are the chain's.
- Only gated SwiGLU layers with H = I = 4,096 are relaid. The two BF16 expert layers keep their own path.

Calls: every call of a relaid layer runs kf35p. There is no CUTEDSL fallback: its kernels cannot read the relaid
weights.
- Any row count is served. The scratch is reserved for ``MUSESPARK_OPEN_DWDP_KF_MOE_MAX_ROWS`` tokens (default
  16,384) at load, before KV sizing, and grows if a larger call comes.
- ``do_finalize`` True finalizes with ``moe_unpermute_inplace`` as the chain does. Zero rows return as the chain does.
- An all-to-all / DeepEP / locality-domain call is not a DWDP context call and raises; it never occurs there.

Logging: an install line; one line per relaid layer at load; one line at the first call with the relaid layer list;
a per-rank 60-s call counter by row band.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Dict, Optional

import torch

from tensorrt_llm.logger import logger

TAG = "[musespark_open]"
LEVER = "dwdp_kf_moe"
H = 4096
INTER = 4096
E = 256
TOPK = 8
TILE = 256
MAX_ROWS = int(os.environ.get("MUSESPARK_OPEN_DWDP_KF_MOE_MAX_ROWS", "16384"))
BANDS = (1024, 4096, 8192, 16384)

_STATE = dict(
    installed=False,
    allowed=set(),
    relaid=[],
    first_call=False,
    calls=[0] * (len(BANDS) + 1),
    rows=0,
    t_report=0.0,
    lock=threading.Lock(),
)
_KF = {"mod": None}
_ALPHA: Dict[tuple, tuple] = {}


def _kf():
    if _KF["mod"] is None:
        from . import kf35p as mod

        _KF["mod"] = mod
    return _KF["mod"]


def fc1_kf_rows(i: int = INTER) -> torch.Tensor:
    """kf35p FC1 row r <- CUTEDSL FC1 row: kf35p's gated order (32-row blocks: rows 0-7 up of columns 2kk, 8-15 gate,
    16-23 up of 2kk+1, 24-31 gate; 256-row N tiles of 128 output columns) from the granularity-64 [up, gate]
    interleave."""
    r = torch.arange(2 * i)
    n, s, q = r // 256, (r % 256) // 32, r % 32
    o, t = q // 16, q % 16
    gate = (t >= 8).long()
    kk = t % 8
    col = n * 128 + (s // 2) * 32 + (s % 2) * 16 + 2 * kk + o
    src = (col // 64) * 128 + gate * 64 + col % 64
    assert torch.equal(torch.sort(src).values, torch.arange(2 * i)), (
        "fc1 row map is not a permutation"
    )
    return src


def fc2_kf_rows(h: int = H) -> torch.Tensor:
    """kf35p FC2 row a <- logical output column (n-shuffle inside every 32-row group: stored row l is column
    4 (l % 8) + l // 8)."""
    a = torch.arange(h)
    al = a % 32
    src = a - al + 4 * (al % 8) + al // 8
    assert torch.equal(torch.sort(src).values, torch.arange(h)), "fc2 row map is not a permutation"
    return src


def _relayout(module) -> bool:
    """Relay one CUTEDSL NVFP4 expert module's local experts into kf35p's row order (after the method's interleave)."""
    from tensorrt_llm._torch.utils import swizzle_sf, unswizzle_sf

    w13, s13 = module.w3_w1_weight.data, module.w3_w1_weight_scale.data
    w2, s2 = module.w2_weight.data, module.w2_weight_scale.data
    n_loc = int(w13.shape[0])
    dev = w13.device
    p1, p2 = fc1_kf_rows().to(dev), fc2_kf_rows().to(dev)
    sf_dt = torch.uint8  # (block_scale_interleave(_reverse) take Byte scale tensors)
    for e in range(n_loc):
        w = w13[e]
        w.copy_(w.view(torch.uint8)[p1].view(w.dtype))
        sf = unswizzle_sf(s13[e].view(sf_dt), 2 * INTER, H).view(2 * INTER, H // 16)
        s13[e].copy_(
            swizzle_sf(sf[p1].contiguous(), 2 * INTER, H)
            .view(2 * INTER, H // 16)
            .view(s13.dtype)
            .reshape(s13[e].shape)
        )
        w = w2[e]
        w.copy_(w.view(torch.uint8)[p2].view(w.dtype))
        sf = unswizzle_sf(s2[e].view(sf_dt), H, INTER).view(H, INTER // 16)
        s2[e].copy_(
            swizzle_sf(sf[p2].contiguous(), H, INTER)
            .view(H, INTER // 16)
            .view(s2.dtype)
            .reshape(s2[e].shape)
        )
    return True


def _eligible(module) -> Optional[str]:
    """None when the module is a kf35p layer, else why not (it keeps the CUTEDSL chain)."""
    from tensorrt_llm._torch.utils import ActivationType

    if not getattr(module, "has_nvfp4", False):
        return "not NVFP4"
    if getattr(module, "activation_type", None) != ActivationType.Swiglu or not getattr(
        module, "is_gated_activation", False
    ):
        return "not gated SwiGLU"
    if (
        int(getattr(module, "hidden_size", -1)) != H
        or int(getattr(module, "intermediate_size_per_partition", -1)) != INTER
    ):
        return (
            f"hidden {getattr(module, 'hidden_size', None)} / intermediate "
            f"{getattr(module, 'intermediate_size_per_partition', None)}"
        )
    if getattr(module, "_locality_domain_runtime", None) is not None:
        return "locality domain"
    if torch.cuda.get_device_capability() != (10, 3):
        return f"sm{torch.cuda.get_device_capability()}"
    # (the packed FP4 storage dtype varies: compare bytes per row, not elements)
    w13, w2 = getattr(module, "w3_w1_weight", None), getattr(module, "w2_weight", None)
    if (
        w13 is None
        or w13.dim() != 3
        or w13.shape[1] != 2 * INTER
        or w13.shape[2] * w13.element_size() != H // 2
    ):
        return f"w3_w1 {None if w13 is None else (tuple(w13.shape), w13.dtype)}"
    if (
        w2 is None
        or w2.dim() != 3
        or w2.shape[1] != H
        or w2.shape[2] * w2.element_size() != INTER // 2
    ):
        return f"w2 {None if w2 is None else (tuple(w2.shape), w2.dtype)}"
    for name, rows, cols in (
        ("w3_w1_weight_scale", 2 * INTER, H // 16),
        ("w2_weight_scale", H, INTER // 16),
    ):
        sf = getattr(module, name, None)
        if (
            sf is None
            or sf.shape[0] != w13.shape[0]
            or sf[0].numel() * sf.element_size() != rows * cols
        ):
            return f"{name} {None if sf is None else (tuple(sf.shape), sf.dtype)}"
    return None


def _reserve(dev, rows: int) -> None:
    kf = _kf()
    need = max(rows, MAX_ROWS)
    cur = kf._BOUNDED.get(dev)
    if cur is not None and cur["t"] >= need:
        return
    t0 = torch.cuda.mem_get_info(dev)[0]
    kf.reserve(need, dev)
    logger.info(
        f"{TAG} dwdp ctx lever {LEVER}: kf35p scratch for {need} tokens "
        f"({kf._BOUNDED[dev]['m']} permuted rows): "
        f"{(t0 - torch.cuda.mem_get_info(dev)[0]) / 2**20:.0f} MiB"
    )


def _alphas(weight_view, global_sf):
    """kf35p operands: FC1 alpha = [gate alpha (256) | global_sf], scalec = up alpha; FC2 alpha = [alpha (256) | 0]."""
    g, u, a2 = (
        weight_view.fc1_global_scale,
        weight_view.fc1_up_global_scale,
        weight_view.fc2_global_scale,
    )
    if u is None:
        u = g
    key = tuple(
        (t.data_ptr(), t._version if not t.is_inference() else None) for t in (g, u, a2, global_sf)
    )
    hit = _ALPHA.get(key)
    if hit is None:
        for name, t in (("fc1 alpha", g), ("fc1 up alpha", u), ("fc2 alpha", a2)):
            if t.numel() != E:
                raise RuntimeError(
                    f"{TAG} dwdp ctx lever {LEVER}: {name} has {t.numel()} values, expected {E}"
                )
        a1 = torch.cat([g.reshape(E).float(), global_sf.reshape(1).float()]).contiguous()
        a2b = torch.cat([a2.reshape(E).float(), torch.zeros(1, device=a2.device)]).contiguous()
        hit = (a1, u.reshape(E).float().contiguous(), a2b)
        _ALPHA.clear()
        _ALPHA[key] = hit
    return hit


def _count(rows: int) -> None:
    st = _STATE
    with st["lock"]:
        b = sum(rows > x for x in BANDS)
        st["calls"][b] += 1
        st["rows"] += rows
        now = time.monotonic()
        if now - st["t_report"] >= 60.0:
            if st["t_report"] > 0:
                labels = ["<=1K", "1K-4K", "4K-8K", "8K-16K", ">16K"]
                logger.info(
                    f"{TAG} dwdp ctx lever {LEVER}: kf35p calls in 60 s by rows "
                    + ", ".join(f"{label} {c}" for label, c in zip(labels, st["calls"]))
                    + f"; rows {st['rows']}"
                )
            st["calls"] = [0] * (len(BANDS) + 1)
            st["rows"] = 0
            st["t_report"] = now


def _run_moe_nvfp4_kf(orig):
    def run_moe_nvfp4(
        self,
        x,
        token_selected_experts,
        token_final_scales,
        x_sf=None,
        moe_output=None,
        enable_alltoall=False,
        weight_view=None,
        recv_expert_count=None,
        deep_ep_expert_capacity=None,
        use_deep_ep_direct_metadata=False,
        do_finalize=True,
    ):
        if not getattr(self, "_kf35p", False):
            return orig(
                self,
                x,
                token_selected_experts,
                token_final_scales,
                x_sf=x_sf,
                moe_output=moe_output,
                enable_alltoall=enable_alltoall,
                weight_view=weight_view,
                recv_expert_count=recv_expert_count,
                deep_ep_expert_capacity=deep_ep_expert_capacity,
                use_deep_ep_direct_metadata=use_deep_ep_direct_metadata,
                do_finalize=do_finalize,
            )
        if (
            enable_alltoall
            or recv_expert_count is not None
            or use_deep_ep_direct_metadata
            or getattr(self, "_locality_domain_runtime", None) is not None
        ):
            raise RuntimeError(
                f"{TAG} dwdp ctx lever {LEVER}: an all-to-all / DeepEP / "
                f"locality-domain call on a relaid "
                "layer (not a DWDP context call)"
            )
        assert weight_view is not None and x_sf is not None
        rows = int(token_selected_experts.size(0))
        if moe_output is None and do_finalize:
            moe_output = torch.empty(
                (token_final_scales.size(0), self.hidden_size),
                dtype=torch.bfloat16,
                device=x.device,
            )
        if rows == 0:
            return moe_output
        if not _STATE["first_call"]:
            _STATE["first_call"] = True
            logger.info(
                f"{TAG} dwdp ctx lever {LEVER}: kf35p serves {len(_STATE['relaid'])} layers "
                f"{sorted(_STATE['relaid'])}"
            )
        if (
            int(weight_view.expert_size_per_partition) != E
            or int(weight_view.slot_start) != 0
            or int(self.num_slots) != E
            or int(weight_view.w3_w1_weight.shape[0]) != E
        ):
            raise RuntimeError(
                f"{TAG} dwdp ctx lever {LEVER}: kf35p serves 256 bound experts (DWDP TP1); this call has "
                f"{weight_view.expert_size_per_partition} from slot {weight_view.slot_start} of {self.num_slots}"
            )
        k = int(token_selected_experts.size(1))
        t2e, t2lim, e2p, p2e, _npad, nnt = torch.ops.trtllm.moe_sort(
            token_selected_experts=token_selected_experts,
            token_final_scales=token_final_scales,
            num_experts=E,
            top_k=k,
            local_expert_offset=0,
            local_num_experts=E,
            tile_tokens_dim=TILE,
        )
        kf = _kf()
        dev = x.device
        _reserve(dev, rows)
        while kf._BOUNDED[dev]["m"] < t2e.numel() * TILE:
            _reserve(dev, 2 * max(rows, kf._BOUNDED[dev]["t"]))
        a1, up, a2 = _alphas(weight_view, self.fc2_input_scale)
        out = torch.empty(p2e.numel(), self.hidden_size, dtype=torch.bfloat16, device=dev)
        kf.gemm_stage(
            (t2e, t2lim, e2p, p2e.reshape(-1), nnt.reshape(-1)),
            x,
            x_sf,
            token_selected_experts,
            token_final_scales,
            weight_view.w3_w1_weight,
            weight_view.fc1_weight_scale,
            weight_view.w2_weight,
            weight_view.fc2_weight_scale,
            a1,
            up,
            a2,
            out,
            e2p,
        )
        _count(rows)
        if not do_finalize:
            return out, token_final_scales, e2p
        torch.ops.trtllm.moe_unpermute_inplace(
            permuted_input=out,
            output=moe_output,
            expanded_idx_to_permuted_idx=e2p,
            topk_scales=token_final_scales,
        )
        return moe_output

    run_moe_nvfp4._kf35p_wrapper = True
    return run_moe_nvfp4


def install(text_model) -> int:
    """Patch the CUTEDSL NVFP4 method's weight finalization (relayout) and the backend's NVFP4 call (kf35p for relaid
    layers). Returns how many CUTEDSL expert modules the model holds (relaid at load if eligible)."""
    from tensorrt_llm._torch.moe.fused_moe import fused_moe_cute_dsl as _fm
    from tensorrt_llm._torch.moe.fused_moe import quantization as _q

    method = _q.NVFP4CuteDslFusedMoEMethod
    if not getattr(method.process_weights_after_loading, "_kf35p_wrapper", False):
        orig_pwal = method.process_weights_after_loading

        def process_weights_after_loading(self, module):
            orig_pwal(self, module)
            if id(module) not in _STATE["allowed"]:
                return  # not an expert module of the DWDP text model (e.g. a drafter's): untouched, CUTEDSL chain
            why = _eligible(module)
            if why is not None:
                module._kf35p = False
                logger.info(
                    f"{TAG} dwdp ctx lever {LEVER}: layer "
                    f"{getattr(module, 'layer_idx', '?')} keeps the CUTEDSL "
                    f"chain ({why})"
                )
                return
            _relayout(module)
            module._kf35p = True
            _STATE["relaid"].append(getattr(module, "layer_idx", -1))
            _reserve(module.w3_w1_weight.device, MAX_ROWS)
            logger.info(
                f"{TAG} dwdp ctx lever {LEVER}: layer {getattr(module, 'layer_idx', '?')}: "
                f"{int(module.w3_w1_weight.shape[0])} local experts relaid into kf35p row order"
            )

        process_weights_after_loading._kf35p_wrapper = True
        method.process_weights_after_loading = process_weights_after_loading
    cls = _fm.CuteDslFusedMoE
    if not getattr(cls.run_moe_nvfp4, "_kf35p_wrapper", False):
        cls.run_moe_nvfp4 = _run_moe_nvfp4_kf(cls.run_moe_nvfp4)
    # only the text model's own expert modules are relaid (DWDP pulls exactly these); any other CUTEDSL module in the
    # process (a drafter's) keeps the chain: _kf35p stays unset, the wrapper calls the original
    mods = [m for m in text_model.modules() if isinstance(m, cls)]
    _STATE["allowed"] = {id(m) for m in mods}
    n = len(mods)
    _STATE["installed"] = True
    return n
