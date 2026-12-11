# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the Gated-DeltaNet entries `flashinfer_chunk_gated_delta_rule__inplace`,
`gdn_cached_replay_cute__verify` and `causal_conv1d_token_major__verify` over their certified
cells, and for launches no cell reaches. Engine-sized state pools are reserved virtual ranges mapped under
the touched slots only (`_SparsePage`); every other byte of their pages is checked unchanged."""

from __future__ import annotations

import math
import types
import warnings
import zlib

import cuda.bindings.driver as cuda_drv
import pytest
import torch
import torch.nn.functional as F
from flashinfer.gdn_kernels.delta_rule_dsl.varlen_helper import should_use_cp_host
from flashinfer.utils import get_compute_capability, get_device_name, get_device_sm_count

import tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.causal_conv1d_token_major__verify as ctm  # noqa: E501
import tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_cached_replay_cute__verify as cr  # noqa: E501
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.causal_conv1d_token_major__verify import (  # noqa: E501
    causal_conv1d_token_major,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.flashinfer_chunk_gated_delta_rule__inplace import (  # noqa: E501
    INPLACE_MAX_TOKENS,
    flashinfer_chunk_gated_delta_rule,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_prefill_conv_post import (  # noqa: E501
    HEAD_K_DIM,
    HEAD_V_DIM,
    NUM_K_HEADS,
    NUM_V_HEADS,
)
from tensorrt_llm._torch.modules.fla.cache_manager import (
    MIN_REPLAY_HISTORY_SIZE,
    ReplayStateUpdateMetadata,
    _advance_replay_state,
)
from tensorrt_llm._torch.modules.fla.cached_replay import (
    CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE,
    commit_gdn_cached_replay_history_layers,
)
from tensorrt_llm._torch.modules.mamba.replay_metadata import (
    REPLAY_WORK_ITEM_WIDTH,
    _build_replay_work_items_triton,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import ULP, certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "the Gated-DeltaNet entries require a CUDA device"

DEV = "cuda"
#: Key heads, value heads, key and value head dims of the whole layer (tp1, a dep4 rank).
H, HV, K, V = NUM_K_HEADS, NUM_V_HEADS, HEAD_K_DIM, HEAD_V_DIM
#: Most query rows a request has in a verify step (max_draft_len + 1): the cached replay kernel
#: asserts T <= 8.
MAX_VERIFY_WIDTH = 8


# ------------------------------------------------- reserved pages, mapped where touched ---


def _scattered(n: int, slots: int) -> list[int]:
    """`n` distinct slots: both ends, then a stride-37 walk (coprime to every `slots - 2` here)."""
    rest = [(i * 37 + 4) % (slots - 2) + 1 for i in range(max(n - 2, 0))]
    picked = ([slots - 1, 0] + rest)[:n]
    assert len(set(picked)) == n, (n, slots)
    return picked


def _check(result):
    err, *value = result
    assert err == cuda_drv.CUresult.CUDA_SUCCESS, err
    return value[0] if len(value) == 1 else value


#: Array-interface type of each pool dtype; bf16 has none, so it is read as int16 and viewed.
_TYPESTR = {torch.float32: ("<f4", torch.float32), torch.bfloat16: ("<i2", torch.int16)}


class _ArrayInterface:
    def __init__(self, ptr: int, shape, strides_bytes, typestr: str):
        self.__cuda_array_interface__ = dict(
            shape=tuple(shape),
            strides=tuple(strides_bytes),
            typestr=typestr,
            data=(ptr, False),
            version=2,
        )


class _SparsePage:
    """A reserved virtual range of `elems` `dtype` elements with physical memory mapped under
    `regions` (element ranges) only, so a stray access faults."""

    def __init__(self, elems: int, regions, dtype: torch.dtype):
        self.dtype, self.es = dtype, torch.empty((), dtype=dtype).element_size()
        dev = torch.cuda.current_device()
        prop = cuda_drv.CUmemAllocationProp()
        prop.type = cuda_drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cuda_drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = dev
        gran = _check(
            cuda_drv.cuMemGetAllocationGranularity(
                prop,
                cuda_drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        )
        es = self.es
        self.size = -(-elems * es // gran) * gran
        self.va = int(_check(cuda_drv.cuMemAddressReserve(self.size, gran, 0, 0)))
        spans = sorted(
            ((lo * es) // gran * gran, min(-(-hi * es // gran) * gran, self.size))
            for lo, hi in regions
        )
        merged = []
        for lo, hi in spans:
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        access = cuda_drv.CUmemAccessDesc()
        access.location.type = cuda_drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = dev
        access.flags = cuda_drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.maps = []
        for lo, hi in merged:
            handle = _check(cuda_drv.cuMemCreate(hi - lo, prop, 0))
            ptr = cuda_drv.CUdeviceptr(self.va + lo)
            _check(cuda_drv.cuMemMap(ptr, hi - lo, 0, handle, 0))
            self.maps.append((ptr, hi - lo, handle))
            _check(cuda_drv.cuMemSetAccess(ptr, hi - lo, [access], 1))

    def view(self, offset: int, shape, strides) -> torch.Tensor:
        typestr, carrier = _TYPESTR[self.dtype]
        es = self.es
        t = torch.as_tensor(
            _ArrayInterface(self.va + es * offset, shape, [es * s for s in strides], typestr),
            device=DEV,
        )
        assert t.dtype == carrier
        return t.view(self.dtype)

    def close(self) -> None:
        torch.cuda.synchronize()
        for ptr, size, handle in self.maps:
            _check(cuda_drv.cuMemUnmap(ptr, size))
            _check(cuda_drv.cuMemRelease(handle))
        _check(cuda_drv.cuMemAddressFree(cuda_drv.CUdeviceptr(self.va), self.size))


class _EnginePool:
    """The stock manager's coalesced state page (`layers` `[v_heads, head_v, head_k]` states a
    slot), viewed at the last layer's sub-page. Mapped under each touched slot's page plus the next
    slot's first layer, and under the view's base (torch reads the device off it)."""

    def __init__(self, slots, layers, used, v_heads, head_v, head_k, dtype, init):
        layer = v_heads * head_v * head_k
        stride = layers * layer
        total = slots * stride
        base = (layers - 1) * layer
        self.used = sorted(set(used))
        self.spans = [(s * stride, min((s + 1) * stride + layer, total)) for s in self.used]
        self.page = _SparsePage(total, [*self.spans, (base, base + layer)], dtype)
        self.own, self.layer = base, layer
        self.pool = self.page.view(
            base, (slots, v_heads, head_v, head_k), (stride, head_v * head_k, head_k, 1)
        )
        self.flat = [self.page.view(lo, (hi - lo,), (1,)) for lo, hi in self.spans]
        for f in self.flat:
            init(f)
        torch.cuda.synchronize()
        self.before = [f.clone() for f in self.flat]

    def dense(self, slots: torch.Tensor):
        """A dense copy of the touched slots and `slots` renumbered into it (-1 stays)."""
        index = {s: i for i, s in enumerate(self.used)}
        compact = torch.stack([self.pool[s] for s in self.used]).contiguous()
        renamed = [index[s] if s >= 0 else -1 for s in slots.tolist()]
        return compact, torch.tensor(renamed, dtype=slots.dtype, device=DEV)

    def touched(self) -> torch.Tensor:
        return torch.stack([self.pool[s] for s in self.used])

    def assert_rest_unchanged(self) -> None:
        """Every mapped byte outside this layer's state of each touched slot is unchanged."""
        torch.cuda.synchronize()
        lo, hi = self.own, self.own + self.layer
        for f, b, s in zip(self.flat, self.before, self.used):
            assert torch.equal(f[:lo], b[:lo]) and torch.equal(f[hi:], b[hi:]), (
                f"slot {s}: the call wrote outside its state"
            )

    def close(self) -> None:
        del self.pool, self.flat
        self.page.close()


# ------------------------------------------------ flashinfer_chunk_gated_delta_rule ---

#: The Triton chunk op's band (rtol bf16 default; atol 2e-3 on `o`, 2e-2 on states): this op is
#: the same class of sum against fp64; a value head reading the wrong key head lands far outside.
CHUNK_RTOL, CHUNK_ATOL_OUTPUT, CHUNK_ATOL_STATE = 1.6e-2, 2e-3, 2e-2
#: Rows past `out[:, :num_tokens]` in a `slice` cell's wider output buffer; they must not change.
_CHUNK_OUTPUT_TAIL = 16


def _chunk_compare(out: tuple, ref: tuple) -> None:
    """`(o, final_state, pool)` against `reference`'s triple; `None` must match."""
    for got, want, atol in zip(out, ref, (CHUNK_ATOL_OUTPUT, CHUNK_ATOL_STATE, CHUNK_ATOL_STATE)):
        assert (got is None) == (want is None), (got is None, want is None)
        if got is None:
            continue
        assert got.dtype == want.dtype and got.shape == want.shape, (
            (got.dtype, got.shape),
            (want.dtype, want.shape),
        )
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got.float(), want.float(), rtol=CHUNK_RTOL, atol=atol)


def _flashinfer_path(spec) -> str:
    """The FlashInfer kernel the call reaches: `inplace` for a `has_initial_state` call of at most
    `INPLACE_MAX_TOKENS` tokens, else `cp` when FlashInfer's heuristic picks it, else `chunked`."""
    if "initial" in spec and sum(spec["seqlens"]) <= INPLACE_MAX_TOKENS:
        return "inplace"
    device = torch.device(DEV)
    cp = should_use_cp_host(
        len(spec["seqlens"]) * spec["geometry"][1],
        get_device_sm_count(device),
        get_device_name(device),
        device_capability=get_compute_capability(device),
    )
    return "cp" if cp else "chunked"


def _certified_path(spec) -> str:
    """The pipeline the cell recorded for this GPU (FlashInfer picks it by SM count)."""
    path = spec["fi_path"]
    return path if isinstance(path, str) else path[torch.cuda.get_device_capability()]


def _chunk_build(spec, seed):
    """`(args, engine)`: inputs in a GDN post-conv step's domain (unit-norm q/k, g < 0 in log
    space, beta a sigmoid), and the `_EnginePool` behind the pool or None."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    num_k_heads, num_v_heads, head_k_dim, head_v_dim = spec["geometry"]
    seqlens = spec["seqlens"]
    total = sum(seqlens)
    q = torch.randn(1, total, num_k_heads, head_k_dim, generator=gen, device=DEV)
    k = torch.randn(1, total, num_k_heads, head_k_dim, generator=gen, device=DEV)
    q = q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)
    k = k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    q, k = q.bfloat16(), k.bfloat16()
    v = torch.randn(
        1, total, num_v_heads, head_v_dim, generator=gen, device=DEV, dtype=torch.bfloat16
    )
    a_log = torch.log(torch.rand(num_v_heads, generator=gen, device=DEV) * 15 + 1)
    x = torch.randn(1, total, num_v_heads, generator=gen, device=DEV) + torch.randn(
        num_v_heads, generator=gen, device=DEV
    )
    g = (-torch.exp(a_log) * torch.nn.functional.softplus(x)).float()
    beta = torch.rand(1, total, num_v_heads, generator=gen, device=DEV).sigmoid().float()
    engine = None
    if spec.get("page_layers"):
        engine = _EnginePool(
            spec["slots"],
            spec["page_layers"],
            spec["indices"],
            num_v_heads,
            head_v_dim,
            head_k_dim,
            torch.bfloat16,
            lambda f: f.copy_(torch.randn(f.numel(), generator=gen, device=DEV) * 0.1),
        )
        pool = engine.pool
    else:
        pool = (
            torch.randn(
                spec["slots"], num_v_heads, head_v_dim, head_k_dim, generator=gen, device=DEV
            )
            * 0.1
        ).to(spec.get("pool_dtype", torch.float32))
    cu = torch.tensor([0] + torch.tensor(seqlens).cumsum(0).tolist(), dtype=torch.long, device=DEV)
    indices = torch.tensor(spec["indices"], dtype=torch.int32, device=DEV)
    output = None
    if spec.get("output") == "buffer":
        output = torch.full(
            (1, total, num_v_heads, head_v_dim), -7.0, device=DEV, dtype=torch.bfloat16
        )
    elif spec.get("output") == "slice":
        output = torch.full(
            (1, total + _CHUNK_OUTPUT_TAIL, num_v_heads, head_v_dim),
            -7.0,
            device=DEV,
            dtype=torch.bfloat16,
        )[:, :total]
    extra = {}
    if "initial" in spec:
        extra["has_initial_state"] = torch.tensor(spec["initial"], dtype=torch.bool, device=DEV)
    if spec.get("linear_gate"):
        extra["linear_gate"] = True
        g = torch.exp(g)
    args = dict(
        **extra,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=None,
        initial_state=pool,
        initial_state_indices=indices,
        inplace_indexed_state_update=True,
        output_final_state=False,
        cu_seqlens=cu,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
        output=output,
        state_workspace=None,
    )
    return args, engine


def _check_flashinfer_chunk_gated_delta_rule(cell) -> None:
    args, engine = _chunk_build(cell.spec, seed=zlib.crc32(cell.why.encode()))
    pool = pool_before = None
    try:
        if engine is None:
            pool = args["initial_state"]
            pool_before = pool.clone()
            ref = flashinfer_chunk_gated_delta_rule.reference(**args)
        else:
            compact, renamed = engine.dense(args["initial_state_indices"])
            ref = flashinfer_chunk_gated_delta_rule.reference(
                **dict(args, initial_state=compact, initial_state_indices=renamed)
            )
        output = args["output"]
        full = None if output is None else output._base
        tail_before = None if full is None else full[:, output.shape[1] :].clone()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            o, final_state = flashinfer_chunk_gated_delta_rule(**args)
        # FlashInfer falls back from a CP heuristic match with a RuntimeWarning, so a CP
        # cell certifies the CP pipeline only if none was raised.
        fallback = [str(w.message) for w in caught if "falling back to non-CP" in str(w.message)]
        path = "chunked" if fallback else _flashinfer_path(cell.spec)

        got_pool = pool if engine is None else engine.touched()
        _chunk_compare((o, final_state, got_pool), ref)
        if "fi_path" in cell.spec:
            assert path == _certified_path(cell.spec), (path, fallback)
        if output is not None:
            assert o.data_ptr() == output.data_ptr(), "output= must be written in place"
        if tail_before is not None:
            assert torch.equal(full[:, output.shape[1] :], tail_before), "rows past output written"
        if engine is None:
            named = set(args["initial_state_indices"].tolist())
            unnamed = [s for s in range(pool.shape[0]) if s not in named]
            assert torch.equal(pool[unnamed], pool_before[unnamed]), "unnamed slots written"
        else:
            engine.assert_rest_unchanged()
    finally:
        if engine is not None:
            engine.close()


# ------------------------------------------------------- the cached-replay test harness ---

#: `replay_history_size` = max(MIN_REPLAY_HISTORY_SIZE, T): the minimum at every T <= 8.
HIST = MIN_REPLAY_HISTORY_SIZE
BF16_ULP = ULP[torch.bfloat16]

#: This checkpoint's GDN `A_log` / `dt_bias` statistics: mean, standard deviation, range.
A_LOG_STATS = (1.006, 1.487, (-7.125, 5.0625))
DT_BIAS_STATS = (-4.411, 1.732, (-11.4375, 2.53125))

#: Element gate of the bf16 members (output, old_u, old_k), in bf16 ulps of their block's absmax:
#: the kernel rounds q, k and the history-mixing coefficients to bf16 before its dots.
_ELEMENT_ULPS = 4.0
#: Relative-RMS gate of the output, in bf16 ulps.
_OUTPUT_RMS_ULPS = 1.5
#: Element gate of an fp32 checkpoint state, relative to its (slot, head) absmax: the commit
#: splits each history term into bf16 hi and lo parts (~16 bits), up to 16 terms within 2^-17.
_STATE_TOL = 2.0**-13
#: Element gate of a bf16 checkpoint state: that fp32 commit rounded once, as the reference's is,
#: so the two are equal or adjacent, at most 2 ulps of the head's absmax apart.
_BF16_STATE_ULPS = 2.0
#: Gate of the log-decays, |dG| <= atol + rtol * |G|: G enters only as exp(G_t - G_j), atol is an
#: eighth of a bf16 ulp of the u it scales, rtol covers the cumsum where |G| reaches thousands.
_G_ATOL, _G_RTOL = 2.0**-11, 2.0**-18


def _gate(name, got, want, element, rms=None):
    """Every element of `got` within `element` of its block's absmax in `want` (a block is the
    last two dims, so a near-silent element's rounding does not read as relative noise)."""
    block = got.shape[-2] * got.shape[-1]
    g, w = got.float().reshape(-1, block), want.float().reshape(-1, block)
    keep = ~torch.isnan(w).any(1)
    g, w = g[keep], w[keep]
    scale = w.abs().amax(1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    ratio = ((g - w).abs() / scale).nan_to_num(nan=float("inf"))
    worst = ratio.max().item() if ratio.numel() else 0.0
    assert worst <= element, (
        f"{name}: an element is {worst:.3e} of its block's absmax from the reference "
        f"(gate {element:.3e})"
    )
    if rms is not None and w.numel():
        rel = ((g - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt().clamp_min(1e-30)).item()
        assert rel <= rms, f"{name}: relative RMS {rel:.3e} exceeds {rms:.3e}"


def _replay_compare(out: tuple, ref: tuple) -> None:
    """`(returned, ssm_states, old_u, old_k, old_G)` against `reference`'s five by the gates above;
    a member `None` on both sides is skipped (the exact twin compares the output alone)."""
    names = ("output", "ssm_states", "old_u", "old_k", "old_G")
    assert len(out) == len(ref) == len(names)
    for name, got, want in zip(names, out, ref):
        assert (got is None) == (want is None), f"{name}: present on one side only"
        if got is None:
            continue
        assert got.dtype == want.dtype and got.shape == want.shape, (
            name,
            (got.dtype, tuple(got.shape)),
            (want.dtype, tuple(want.shape)),
        )
        if name == "old_G":
            torch.testing.assert_close(got, want, rtol=_G_RTOL, atol=_G_ATOL, msg=name)
        elif name == "ssm_states":
            bf16 = got.dtype == torch.bfloat16
            _gate(name, got, want, _BF16_STATE_ULPS * BF16_ULP if bf16 else _STATE_TOL)
        else:
            rms = _OUTPUT_RMS_ULPS * BF16_ULP if name == "output" else None
            _gate(name, got, want, _ELEMENT_ULPS * BF16_ULP, rms)


def _seed(why):
    return zlib.crc32(why.encode())


def _gating(gen, layers, hv=HV):
    """Per-layer A_log / dt_bias around the checkpoint's statistics; head 0 pinned to the corner
    that forgets everything every token (g ~ -400), head 1 to the one that hardly decays."""
    (a_mean, a_std, a_range), (d_mean, d_std, d_range) = A_LOG_STATS, DT_BIAS_STATS
    a_log = torch.randn(layers, hv, generator=gen, device=DEV) * a_std + a_mean
    dt_bias = torch.randn(layers, hv, generator=gen, device=DEV) * d_std + d_mean
    a_log, dt_bias = a_log.clamp(*a_range), dt_bias.clamp(*d_range)
    a_log[:, 0], dt_bias[:, 0] = a_range[1], d_range[1]
    a_log[:, 1], dt_bias[:, 1] = a_range[0], d_range[0]
    return a_log.contiguous(), dt_bias.contiguous()


def _unit(x):
    return (x / x.norm(dim=-1, keepdim=True)).to(torch.bfloat16)


class _ReplayEnginePage:
    """The stock page with the bench's `layers` on top, mapped under each touched slot's page, the
    next slot's first sub-page (where an overrun lands) and slot 0's page (the views' base)."""

    def __init__(self, slots, page_layers, layers, used, hv, dtype, gen):
        state = hv * V * K
        stride = page_layers * state
        total = slots * stride
        self.state, self.stride, self.layers = state, stride, layers
        self.top = (page_layers - layers) * state
        self.used = sorted(set(used))
        self.mapped = sorted(set(self.used) | {0})
        self.spans = [(s * stride, min((s + 1) * stride + state, total)) for s in self.mapped]
        self.page = _SparsePage(total, self.spans, dtype)
        self.pools = [
            self.page.view(self.top + j * state, (slots, hv, V, K), (stride, V * K, K, 1))
            for j in range(layers)
        ]
        self.flat = [self.page.view(lo, (hi - lo,), (1,)) for lo, hi in self.spans]
        for f in self.flat:
            f.normal_(0.0, 0.5, generator=gen)
        torch.cuda.synchronize()
        self.before = [f.clone() for f in self.flat]

    def assert_rest_unchanged(self) -> None:
        """Every mapped byte outside the touched slots' own sub-pages is what it was."""
        torch.cuda.synchronize()
        lo, hi = self.top, self.top + self.layers * self.state
        for s, f, b in zip(self.mapped, self.flat, self.before):
            if s in self.used:
                same = torch.equal(f[:lo], b[:lo]) and torch.equal(f[hi:], b[hi:])
            else:
                same = torch.equal(f, b)
            assert same, f"slot {s}: the page was written outside the cell's sub-pages"

    def close(self) -> None:
        del self.pools, self.flat, self.before
        self.page.close()


class _ReplayBench:
    """`layers` GDN layers' state as `MambaHybridCacheManagerV2` lays it out, driven as the engine
    drives it (work items, op per layer, all-layer commit, `_advance_replay_state`). `exact=True`
    adds the exact twin: fp32 `reference` over a never-wrapping history advanced by `p += accepted`
    alone. Over an engine page both see a dense copy of the touched slots (`position` maps them)."""

    def __init__(self, spec, seed, exact=True):
        self.spec = spec
        self.path, self.n, self.t = spec["path"], spec["n"], spec["t"]
        self.h, self.hv = spec.get("H", H), spec.get("HV", HV)
        assert spec.get("history_size", HIST) == HIST, spec
        self.width = 2 * self.h * K + self.hv * V
        self.layers = spec.get("layers", 2)
        self.slots = spec.get("slots", 64)
        self.steps = spec.get("steps", 8)
        self.gen = torch.Generator(device=DEV).manual_seed(seed)
        self.cpu = torch.Generator().manual_seed(seed)
        n, t, L, S = self.n, self.t, self.layers, self.slots
        h, hv = self.h, self.hv
        page_layers = spec.get("page_layers")

        if page_layers:
            chosen = torch.tensor(_scattered(n, S))
        else:
            chosen = torch.randperm(S, generator=self.cpu)[:n]
        chosen = chosen.to(torch.int32)
        live_rows = torch.ones(n, dtype=torch.bool)
        dup = tuple(spec.get("dup", ()))
        if dup:
            chosen[list(dup)] = int(chosen[dup[0]])
            # The padding rows' shared slot is nobody's state: the bookkeeping never names it.
            live_rows[list(dup)] = False
        self.state_indices = chosen.to(DEV)
        self.live = self.state_indices[live_rows.to(DEV)].clone()

        state_dtype = spec.get("state_dtype", torch.float32)
        self.page = self.idx = self.position = None
        if page_layers:
            self.page = _ReplayEnginePage(
                S, page_layers, L, chosen.tolist(), hv, state_dtype, self.gen
            )
            self.pool = self.page.pools
            self.layer_stride, self.slot_stride = self.page.state, self.page.stride
            self.idx = torch.tensor(self.page.used, dtype=torch.long, device=DEV)
            self.position = torch.full((S,), -1, dtype=torch.long, device=DEV)
            self.position[self.idx] = torch.arange(self.idx.numel(), device=DEV)
        else:
            # [slots, layers, HV, V, K]: the affine layout whose strides the all-layer commit takes.
            self.backing = (self._randn(S, L, hv, V, K) * 0.5).to(state_dtype)
            self.pool = [self.backing[:, i] for i in range(L)]
            self.layer_stride, self.slot_stride = self.backing.stride(1), self.backing.stride(0)
        self.old_x = torch.zeros(L, S, 2, HIST, hv, V, device=DEV, dtype=torch.bfloat16)
        self.old_B = torch.zeros(L, S, 2, HIST, h, K, device=DEV, dtype=torch.bfloat16)
        self.old_dt = torch.zeros(L, S, 2, hv, HIST, device=DEV)
        self.old_dA = self._randn(L, S, 2, hv, HIST)  # handed over as old_beta; never read
        self.pnat = torch.zeros(S, dtype=torch.int32, device=DEV)
        self.buf = torch.zeros(S, dtype=torch.int32, device=DEV)
        self.a_log, self.dt_bias = _gating(self.gen, L, hv)
        if spec.get("start", "warm") == "warm":
            self.old_x.copy_(self._randn(L, S, 2, HIST, hv, V) * 0.5)
            self.old_B.copy_(_unit(self._randn(L, S, 2, HIST, h, K)))
            raw_a = self._randn(L, S, 2, hv, HIST)
            g = -torch.exp(self.a_log)[:, None, None, :, None] * F.softplus(
                raw_a + self.dt_bias[:, None, None, :, None]
            )
            self.old_dt.copy_(g.cumsum(-1))
            pnat = torch.randint(0, HIST + 1, (S,), generator=self.cpu, dtype=torch.int32)
            live = self.live.long().cpu()
            pnat[live[0]] = HIST  # a wrap at step 0
            if live.numel() > 1:
                pnat[live[1]] = 0  # an append at step 0
            self.pnat.copy_(pnat)
            self.buf.copy_(torch.randint(0, 2, (S,), generator=self.cpu, dtype=torch.int32))
        self.meta = ReplayStateUpdateMetadata(self.pnat, self.buf, t, HIST)
        self.work_items = self.n_writes = None
        if self.path == "all_layer":
            # The engine hands out work items exactly from the all-layer commit's minimum batch.
            assert n >= CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE, n
            self.work_items = torch.zeros(n, REPLAY_WORK_ITEM_WIDTH, dtype=torch.int32, device=DEV)
            self.n_writes = torch.zeros(1, dtype=torch.int32, device=DEV)

        self.exact = exact
        if exact:
            self.depth = HIST + (self.steps + 1) * t
            self.x_pool = [self.compact(p).clone() for p in self.pool]
            rows = self.x_pool[0].shape[0]
            self.x_u = torch.zeros(L, rows, 1, self.depth, hv, V, device=DEV)
            self.x_k = torch.zeros(L, rows, 1, self.depth, h, K, device=DEV)
            self.x_G = torch.zeros(L, rows, 1, hv, self.depth, device=DEV)
            self.x_pnat = self.compact(self.pnat).clone()
            self.x_buf = torch.zeros_like(self.x_pnat)
            for s in self.live.tolist():
                p, b = int(self.pnat[s]), int(self.buf[s])
                c = s if self.position is None else int(self.position[s])
                self.x_u[:, c, 0, :p] = self.old_x[:, s, b, :p].float()
                self.x_k[:, c, 0, :p] = self.old_B[:, s, b, :p].float()
                self.x_G[:, c, 0, :, :p] = self.old_dt[:, s, b, :, :p]

    def _randn(self, *shape, dtype=torch.float32):
        return torch.randn(*shape, generator=self.gen, device=DEV, dtype=dtype)

    def compact(self, per_slot: torch.Tensor) -> torch.Tensor:
        """A per-slot tensor as the reference sees it: over a page, the touched slots' rows."""
        return per_slot if self.idx is None else per_slot[self.idx]

    def compact_indices(self, slots: torch.Tensor) -> torch.Tensor:
        """Slot ids as rows of `compact`'s output (negative ids stay negative)."""
        if self.position is None:
            return slots
        renamed = torch.where(slots >= 0, self.position[slots.long().clamp(min=0)], -1)
        return renamed.to(slots.dtype)

    def close(self) -> None:
        if self.page is not None:
            self.pool = []
            self.page.close()

    def inputs(self):
        """One layer's post-conv `[q|k|v]` rows and raw `a`/`b`, as the verify step passes them."""
        n, t, h, hv = self.n, self.t, self.h, self.hv
        packed = self._randn(n * t, self.width, dtype=torch.bfloat16)
        rows = packed.view(n, t, self.width)
        q = rows[..., : h * K].view(n, t, h, K)
        k = rows[..., h * K : 2 * h * K].view(n, t, h, K)
        v = rows[..., 2 * h * K :].view(n, t, hv, V)
        a = self._randn(n, t, hv, dtype=torch.bfloat16)
        b = self._randn(n, t, hv, dtype=torch.bfloat16)
        return dict(q=q, k=k, v=v, a=a, b=b, packed=packed)

    def kwargs(self, layer, act):
        return dict(
            q=act["q"],
            k=act["k"],
            v=act["v"],
            g=act["a"],
            beta=act["b"],
            ssm_states=self.pool[layer],
            state_indices=self.state_indices,
            old_u=self.old_x[layer],
            old_k=self.old_B[layer],
            old_G=self.old_dt[layer],
            old_beta=self.old_dA[layer],
            cache_buf_idx=self.buf,
            prev_num_accepted_tokens=self.pnat,
            history_size=HIST,
            scale=None,
            use_qk_l2norm_in_kernel=True,
            A_log=self.a_log[layer],
            dt_bias=self.dt_bias[layer],
            launch_with_pdl=False,
            replay_work_items=self.work_items,
            n_writes=self.n_writes,
            packed_qkv=act["packed"],
            use_all_layer_commit=self.path == "all_layer",
            output=None,
        )

    def exact_kwargs(self, layer, kw):
        return dict(
            kw,
            ssm_states=self.x_pool[layer],
            state_indices=self.compact_indices(kw["state_indices"]),
            old_u=self.x_u[layer],
            old_k=self.x_k[layer],
            old_G=self.x_G[layer],
            cache_buf_idx=self.x_buf,
            prev_num_accepted_tokens=self.x_pnat,
            history_size=self.depth,
            replay_work_items=None,
            n_writes=None,
            use_all_layer_commit=False,
            output=None,
        )

    def adopt_exact(self, layer, ref):
        assert torch.equal(ref[1], self.x_pool[layer]), "the twin must never wrap"
        self.x_u[layer].copy_(ref[2])
        self.x_k[layer].copy_(ref[3])
        self.x_G[layer].copy_(ref[4])

    def state(self, layer):
        return self.pool[layer], self.old_x[layer], self.old_B[layer], self.old_dt[layer]

    def observed(self, layer):
        """`state(layer)` through `compact`, as `reference`'s results are laid out."""
        return tuple(self.compact(x) for x in self.state(layer))

    def prepare(self):
        if self.path == "all_layer":
            self.work_items.zero_()
            _build_replay_work_items_triton(
                self.live, self.pnat, self.buf, self.work_items, self.n_writes, self.t, HIST
            )

    def commit(self):
        if self.path == "all_layer":
            commit_gdn_cached_replay_history_layers(
                ssm_states=self.pool[0],
                ssm_state_num_layers=self.layers,
                ssm_state_layer_stride=self.layer_stride,
                ssm_state_slot_stride=self.slot_stride,
                old_u=self.old_x,
                old_k=self.old_B,
                old_G=self.old_dt,
                replay_work_items=self.work_items,
                n_writes=self.n_writes,
                history_size=HIST,
            )

    def draw_acceptance(self):
        """Accepted tokens per live row, bonus token included, by `spec["accept"]`."""
        mode = self.spec.get("accept", "random")
        rows = self.live.numel()
        if mode == "full":
            return torch.full((rows,), self.t, dtype=torch.int32, device=DEV)
        assert mode == "random", mode
        return torch.randint(1, self.t + 1, (rows,), generator=self.cpu, dtype=torch.int32).to(DEV)

    def accept(self, accepted):
        _advance_replay_state(self.meta, self.live, accepted)
        if self.exact:
            self.x_pnat[self.compact_indices(self.live).long()] += accepted

    def writes(self):
        """This step's append mask `[slots, 2, HIST]`, wrapping slot ids, and exact-fill count."""
        s = self.live.long()
        p, b = self.pnat[s].long(), self.buf[s].long()
        wrap = p + self.t > HIST
        half, start = torch.where(wrap, 1 - b, b), torch.where(wrap, 0, p)
        mask = torch.zeros(self.slots, 2, HIST, dtype=torch.bool, device=DEV)
        for t in range(self.t):
            mask[s, half, start + t] = True
        return mask, s[wrap], int((p + self.t == HIST).sum())


# -------------------------------------------------------------- gdn_cached_replay_cute__verify ---
# Each cell drives consecutive verify steps through `_ReplayBench`, holding every call to the
# entry's `reference` on its own inputs and every output to the exact twin.


_grc_op = cr.gdn_cached_replay_cute
GRC_K, GRC_V = cr.K, cr.V


def _grc_gates(bench, act, strided):
    """The raw a / b `[N, T, HV]`: contiguous, or the same values as column views of the rank's
    `[N*T, conv + z + 2 HV]` input projection, as the target hands them over."""
    if not strided:
        return act["a"], act["b"]
    n, t, hv = bench.n, bench.t, bench.hv
    conv, z = 2 * bench.h * GRC_K + hv * GRC_V, hv * GRC_V
    proj = torch.randn(n * t, conv + z + 2 * hv, device=DEV, dtype=torch.bfloat16)
    a = proj[:, conv + z : conv + z + hv]
    b = proj[:, conv + z + hv :]
    a.copy_(act["a"].reshape(n * t, hv))
    b.copy_(act["b"].reshape(n * t, hv))
    a, b = a.reshape(n, t, hv), b.reshape(n, t, hv)
    assert a.stride() == (t * proj.shape[1], proj.shape[1], 1), a.stride()
    return a, b


def _grc_reference(bench, kw):
    """The entry's `reference` on a call's arguments, every per-slot buffer through `compact`."""
    if bench.idx is None:
        return _grc_op.reference(**kw)
    per_slot = (
        "ssm_states",
        "old_u",
        "old_k",
        "old_G",
        "old_beta",
        "cache_buf_idx",
        "prev_num_accepted_tokens",
    )
    compact = {name: bench.compact(kw[name]) for name in per_slot}
    return _grc_op.reference(
        **dict(kw, **compact, state_indices=bench.compact_indices(kw["state_indices"]))
    )


def _grc_drive(cell, bench) -> None:
    strided = cell.spec.get("strided_gates", False)
    wraps = appends = 0
    for _ in range(bench.steps):
        mask, wrapped, _ = bench.writes()
        wraps += wrapped.numel()
        appends += bench.live.numel() - wrapped.numel()
        bench.prepare()
        after_commit = []
        for layer in range(bench.layers):
            act = bench.inputs()
            kw = bench.kwargs(layer, act)
            kw["g"], kw["beta"] = _grc_gates(bench, act, strided)
            _, u, k, G = bench.state(layer)
            before = dict(u=u.clone(), k=k.clone(), G=G.clone(), dA=bench.old_dA[layer].clone())
            ref = _grc_reference(bench, kw)
            exact = _grc_op.reference(**bench.exact_kwargs(layer, kw))
            committed = None
            if bench.path == "all_layer":
                committed = _grc_reference(
                    bench,
                    dict(kw, replay_work_items=None, n_writes=None, use_all_layer_commit=False),
                )
            got = _grc_op(**kw)
            _replay_compare((got, *bench.observed(layer)), ref)
            _, u, k, G = bench.state(layer)
            assert torch.equal(bench.old_dA[layer], before["dA"]), "old_beta is never written"
            assert torch.equal(u[~mask], before["u"][~mask]), "old_u written outside the append"
            assert torch.equal(k[~mask], before["k"][~mask]), "old_k written outside the append"
            Gt, Gt0 = G.transpose(-1, -2), before["G"].transpose(-1, -2)
            assert torch.equal(Gt[~mask], Gt0[~mask]), "old_G written outside the append"
            bench.adopt_exact(layer, exact)
            after_commit.append((got, exact, committed))
        bench.commit()
        for layer, (got, exact, committed) in enumerate(after_commit):
            if committed is not None:
                # The partitioned call plus the manager's commit equals the in-kernel commit.
                _replay_compare((got, *bench.observed(layer)), committed)
            _replay_compare((got, None, None, None, None), (exact[0], None, None, None, None))
        if bench.page is not None:
            bench.page.assert_rest_unchanged()
        bench.accept(bench.draw_acceptance())
    assert wraps > 0 and appends > 0, f"the cell never wrapped or appended ({wraps}, {appends})"


def _grc_drive_padding(cell) -> None:
    """Trailing rows sharing one slot, as CUDA-graph padding does: the unique rows and every
    other slot match the reference run on the unique rows alone."""
    spec = {k_: v_ for k_, v_ in cell.spec.items() if k_ not in ("page_layers",)}
    spec["slots"] = 24
    bench = _ReplayBench(spec, seed=_seed(cell.why), exact=False)
    dup = spec["dup"]
    unique = bench.n - len(dup)
    shared = int(bench.state_indices[unique])
    others = torch.ones(bench.slots, dtype=torch.bool, device=DEV)
    others[shared] = False
    for _ in range(bench.steps):
        for layer in range(bench.layers):
            act = bench.inputs()
            kw = bench.kwargs(layer, act)
            kw["g"], kw["beta"] = _grc_gates(bench, act, spec.get("strided_gates", False))
            alone = dict(
                kw,
                q=kw["q"][:unique],
                k=kw["k"][:unique],
                v=kw["v"][:unique],
                g=kw["g"][:unique],
                beta=kw["beta"][:unique],
                state_indices=kw["state_indices"][:unique],
                packed_qkv=act["packed"][: unique * bench.t],
            )
            ref = _grc_op.reference(**alone)
            got = _grc_op(**kw)
            pool, u, k, G = bench.state(layer)
            _replay_compare(
                (got[:unique], pool[others], u[others], k[others], G[others]),
                (ref[0], *(x[others] for x in ref[1:])),
            )
        bench.accept(bench.draw_acceptance())


def _check_gdn_cached_replay_cute(cell) -> None:
    if "dup" in cell.spec:
        _grc_drive_padding(cell)
    else:
        bench = _ReplayBench(cell.spec, seed=_seed(cell.why))
        try:
            _grc_drive(cell, bench)
        finally:
            bench.close()


#: Geometries the FP8 ModelCores call the entry at: a tp4/tep4 rank's heads and a dep4 rank's
#: (Qwen3.8-Flash-Next), Qwen4-35B-A3B's at tp1.
_GRC_GEOMETRIES = {"tep4": (cr.RANK_K_HEADS, cr.RANK_V_HEADS), "dep4": (16, 48), "q4": (16, 32)}


def _grc_rank_spec(geometry, **spec):
    h, hv = _GRC_GEOMETRIES[geometry]
    return dict(state_dtype=torch.bfloat16, H=h, HV=hv, **spec)


def _variant_replay_graph(n, path, geometry, pdl) -> None:
    """Two replay layers (and the all-layer commit when partitioned) captured once and replayed on
    new activations with acceptance between: bitwise the same steps run eagerly on twin state."""
    t = 4
    spec = _grc_rank_spec(geometry, path=path, n=n, t=t, layers=2, slots=40)
    seed = 9100 + n
    eager, graph, warm = (_ReplayBench(spec, seed, exact=False) for _ in range(3))
    acts = [warm.inputs() for _ in range(2)]
    gates = [_grc_gates(warm, act, True) for act in acts]

    def step(b):
        b.prepare()
        outs = []
        for layer in range(2):
            kw = b.kwargs(layer, acts[layer])
            kw["g"], kw["beta"] = gates[layer]
            kw["launch_with_pdl"] = pdl
            outs.append(_grc_op(**kw))
        b.commit()
        return outs

    step(warm)
    torch.cuda.synchronize()
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured):
        outs_graph = step(graph)
    refill = torch.Generator(device=DEV).manual_seed(seed + 1)
    for _ in range(3):
        for act, (a, b) in zip(acts, gates):
            for x in (act["packed"], a, b):
                x.copy_(torch.randn(x.shape, generator=refill, device=DEV, dtype=x.dtype))
        outs_eager = step(eager)
        captured.replay()
        torch.cuda.synchronize()
        for e, g in zip(outs_eager, outs_graph):
            assert torch.equal(e, g), "replayed output differs from eager"
        for name in ("backing", "old_x", "old_B", "old_dt", "pnat", "buf"):
            assert torch.equal(getattr(eager, name), getattr(graph, name)), f"{name} differs"
        accepted = eager.draw_acceptance()
        eager.accept(accepted)
        graph.accept(accepted)


# ------------------------------------------------ the replay history at slots of its own ---


def _replay_pages(slots, layers, h, hv):
    """The history and its bookkeeping in pages of their own, as a manager keeps them in its
    KVCM pool: one page per replay slot holding every layer's `old_u`, then every layer's
    `old_k`, then every layer's `old_G`, then the pending count and the half (int32), and 8
    bytes nobody writes; every byte 0xFF (NaN history, counts of -1) until written. The
    `[layers, slots, ...]` history views have the page as their slot stride, the bookkeeping
    columns the page as their element stride; `data` is the `[slots, page]` bytes, `tail`
    the offset of the unwritten bytes."""
    regions = (
        (torch.bfloat16, (2, HIST, hv, V)),
        (torch.bfloat16, (2, HIST, h, K)),
        (torch.float32, (2, hv, HIST)),
    )
    sizes = [math.prod(shape) * dtype.itemsize for dtype, shape in regions]
    page = layers * sum(sizes) + 16
    data = torch.full((slots, page), 0xFF, dtype=torch.uint8, device=DEV)
    flat = data.view(-1)
    views, offset = [], 0
    for (dtype, shape), size in zip(regions, sizes):
        es = dtype.itemsize
        rows = torch.empty(shape, device="meta").stride()
        views.append(
            torch.as_strided(
                flat.view(dtype),
                (layers, slots, *shape),
                (size // es, page // es, *rows),
                offset // es,
            )
        )
        offset += layers * size
    pnat, buf = (
        torch.as_strided(flat.view(torch.int32), (slots,), (page // 4,), offset // 4 + field)
        for field in (0, 1)
    )
    return types.SimpleNamespace(
        data=data, u=views[0], k=views[1], G=views[2], pnat=pnat, buf=buf, tail=offset + 8
    )


class _ReplaySlotBench(_ReplayBench):
    """`_ReplayBench` (the same draws for the same seed) with the history and its bookkeeping
    moved to replay slots of their own (`_replay_pages`): row `i`'s at `replay_indices[i]`, a
    permutation of slots past the checkpoint pool's, so no row's replay slot is a checkpoint
    slot. The work items carry the replay slot as their fifth field; the kernel is handed their
    first `width` fields (4: it reads the replay slot from `replay_indices`), the manager's
    all-layer commit the full items. `writes` is the coupled bench's alone (it reads the
    bookkeeping at the checkpoint slots)."""

    def __init__(self, spec, seed, width):
        super().__init__(spec, seed, exact=False)
        assert "dup" not in spec and "page_layers" not in spec, spec
        n, slots = self.n, self.state_indices.long()
        cpu = torch.Generator().manual_seed(seed + 1)
        replay = torch.randperm(2 * n, generator=cpu)[:n] + self.slots
        self.replay_indices = replay.to(DEV, torch.int32)
        rows = self.replay_indices.long()
        self.pages = _replay_pages(self.slots + 2 * n, self.layers, self.h, self.hv)
        pages = self.pages
        for paged, coupled in zip(
            (pages.u, pages.k, pages.G), (self.old_x, self.old_B, self.old_dt)
        ):
            paged[:, rows] = coupled[:, slots]
        pages.pnat[rows] = self.pnat[slots]
        pages.buf[rows] = self.buf[slots]
        self.old_x, self.old_B, self.old_dt = pages.u, pages.k, pages.G
        self.pnat, self.buf = pages.pnat, pages.buf
        self.meta = ReplayStateUpdateMetadata(self.pnat, self.buf, self.t, HIST)
        self.item_width = width
        self.kernel_items = None

    def prepare(self):
        if self.path == "all_layer":
            self.work_items.zero_()
            _build_replay_work_items_triton(
                self.live,
                self.pnat,
                self.buf,
                self.work_items,
                self.n_writes,
                self.t,
                HIST,
                self.replay_indices,
            )
            full = self.work_items.shape[1]
            self.kernel_items = (
                self.work_items
                if self.item_width == full
                else self.work_items[:, : self.item_width].contiguous()
            )

    def kwargs(self, layer, act):
        kw = super().kwargs(layer, act)
        kw["replay_indices"] = self.replay_indices
        if self.kernel_items is not None:
            kw["replay_work_items"] = self.kernel_items
        return kw

    def accept(self, accepted):
        _advance_replay_state(self.meta, self.replay_indices, accepted)


_SLOT_STATE = ("checkpoint", "old_u", "old_k", "old_G", "pending count", "half")


def _slot_state(bench):
    """A bench's checkpoints, and its rows' history and bookkeeping at their history slots
    (the replay slots, when it has them)."""
    rows = getattr(bench, "replay_indices", bench.state_indices).long()
    return (
        bench.backing,
        bench.old_x[:, rows],
        bench.old_B[:, rows],
        bench.old_dt[:, rows],
        bench.pnat[rows],
        bench.buf[rows],
    )


def _rs_spec(heads, path, n, t):
    h, hv = heads
    return dict(
        state_dtype=torch.bfloat16,
        H=h,
        HV=hv,
        path=path,
        n=n,
        t=t,
        layers=2,
        steps=HIST // t + 3,
    )


#: Replay-slot runs: requests and the work-item width the kernel is handed (None: no work
#: items, the small path, the kernel commits wrapping rows itself).
_REPLAY_SLOT_RUNS = {
    "small_n1": (1, None),
    "small_n4": (4, None),
    "w4_all_layer": (CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE, 4),
    "w5_all_layer": (32, REPLAY_WORK_ITEM_WIDTH),
}


@pytest.mark.parametrize("heads", cr.GEOMETRIES, ids=[f"{h}x{hv}" for h, hv in cr.GEOMETRIES])
@pytest.mark.parametrize("n,width", list(_REPLAY_SLOT_RUNS.values()), ids=list(_REPLAY_SLOT_RUNS))
def test_separate_replay_slots_match_coupled(n, width, heads, certifying) -> None:  # noqa: F811
    """Replay slots that differ from the checkpoint slots give, bit for bit, the coupled run.

    The coupled side is `_ReplayBench`: history and bookkeeping at the checkpoint slots. The
    other (`_ReplaySlotBench`) keeps the same history and bookkeeping at a permuted set of
    replay slots past the checkpoint pool's, in pages holding every layer's rows (a slot stride
    of the whole page, the bookkeeping as strided int32 fields of it), 0xFF elsewhere. Both run
    verify steps through this entry -- strided a / b and PDL, as the target hands them over --
    with checkpoint wraps committed in-kernel (no work items) or by the manager's all-layer
    commit, the kernel handed the work items at `width` fields (4: the replay slot from
    `replay_indices`; 5: from the items' fifth field), then advance their bookkeeping with the
    same acceptance. Each replay-slot call is also held to this entry's `reference` given the
    same `replay_indices`, and no byte of the pages outside the rows' replay slots is written.
    """
    certifying(_grc_op)
    t = 4
    path = "small" if width is None else "all_layer"
    spec = _rs_spec(heads, path, n, t)
    seed = 31 + n
    coupled = _ReplayBench(spec, seed, exact=False)
    paged = _ReplaySlotBench(spec, seed, width or REPLAY_WORK_ITEM_WIDTH)
    sides = (coupled, paged)
    rows = paged.replay_indices.long()
    assert not torch.isin(rows, coupled.state_indices.long()).any()
    wraps = appends = 0
    for step in range(coupled.steps):
        wrapped = coupled.writes()[1].numel()
        wraps += wrapped
        appends += n - wrapped
        for side in sides:
            side.prepare()
        if width is not None:
            assert torch.equal(coupled.n_writes, paged.n_writes)
        for layer in range(coupled.layers):
            act = coupled.inputs()
            a, b = _grc_gates(coupled, act, True)
            outs = []
            ref = None
            for side in sides:
                kw = dict(side.kwargs(layer, act), g=a, beta=b, launch_with_pdl=True)
                if side is paged:
                    ref = _grc_op.reference(**kw)
                outs.append(_grc_op(**kw))
            pool, u, k, G = paged.state(layer)
            _replay_compare(
                (outs[1], pool, u[rows], k[rows], G[rows]),
                (ref[0], ref[1], ref[2][rows], ref[3][rows], ref[4][rows]),
            )
            assert torch.equal(outs[0], outs[1]), f"step {step} layer {layer}: outputs differ"
        for side in sides:
            side.commit()
        accepted = coupled.draw_acceptance()
        for side in sides:
            side.accept(accepted)
        for name, x, y in zip(_SLOT_STATE, _slot_state(coupled), _slot_state(paged)):
            assert torch.equal(x, y), f"step {step}: {name} differs"
    assert wraps > 0 and appends > 0, f"the run never wrapped or appended ({wraps}, {appends})"
    pages = paged.pages
    elsewhere = torch.ones(pages.data.shape[0], dtype=torch.bool, device=DEV)
    elsewhere[rows] = False
    assert (pages.data[elsewhere] == 0xFF).all(), "a page outside the rows' replay slots moved"
    assert (pages.data[:, pages.tail :] == 0xFF).all(), "a page's bytes past its rows moved"


# ------------------------------------------- causal_conv1d_token_major__verify ---


def _ctm_build(rows, p, seed, conv_dim=2560, proj_width=4128, page_layers=36):
    """A rank's verify conv operands (by default a tep4 rank's): the q|k|v column view of a
    [rows * p, proj_width] projection, one layer's view of a `page_layers`-layer conv page, the
    snapshot buffer."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    bf = torch.bfloat16
    width, slots = 4, rows + 5
    proj = torch.randn(rows * p, proj_width, generator=g, device=DEV).to(bf)
    page = torch.randn(slots, page_layers, conv_dim, width - 1, generator=g, device=DEV).to(bf)
    weight = (torch.randn(conv_dim, width, generator=g, device=DEV) * 0.3).to(bf)
    window = torch.zeros(rows + 2, p, conv_dim, width - 1, device=DEV, dtype=bf)
    slot_ids = torch.arange(2, rows + 2, dtype=torch.int32, device=DEV)
    window_rows = torch.arange(rows, dtype=torch.int32, device=DEV)
    return proj, page, weight, window, slot_ids, window_rows


def _check_causal_conv1d_token_major(cell) -> None:
    rows, p, wait = cell.spec["rows"], cell.spec["p"], cell.spec.get("wait", False)
    conv_dim = cell.spec.get("conv_dim", 2560)
    proj, page, weight, window, slot_ids, window_rows = _ctm_build(
        rows,
        p,
        _seed(cell.why),
        conv_dim,
        cell.spec.get("proj_width", 4128),
        cell.spec.get("page_layers", 36),
    )
    page_ref, window_ref = page.clone(), window.clone()
    x = proj[:, :conv_dim]
    causal_conv1d_token_major.is_valid(x, rows, page[:, 7], weight, slot_ids, window, window_rows)
    out = causal_conv1d_token_major(
        x, rows, page[:, 7], weight, slot_ids, window, window_rows, -1, True, wait
    )
    ref = causal_conv1d_token_major.reference(
        x, rows, page_ref[:, 7], weight, slot_ids, window_ref, window_rows, -1
    )
    torch.cuda.synchronize()
    assert out.is_contiguous() and out.shape == (rows * p, conv_dim)
    assert torch.equal(out, ref), "output"
    assert torch.equal(page, page_ref), "the advanced pool"
    assert torch.equal(window, window_ref), "the snapshots"


def _variant_conv_seqs(rows, p, monkeypatch) -> None:
    """The verify conv's multi-sequence kernel (`_AUTO_SEQS` sequences a program, a tep2 rank's
    large batches) bitwise the one-sequence launch, with a pad slot and a ragged sequence count."""
    seqs = ctm._AUTO_SEQS
    g = torch.Generator(device=DEV).manual_seed(rows * 31 + p * 7 + seqs)
    bf = torch.bfloat16
    conv_dim, slots_n = 5120, rows + 7
    proj = torch.randn(rows * p, 8240, generator=g, device=DEV).to(bf)
    page = torch.randn(slots_n, 12, conv_dim, 3, generator=g, device=DEV).to(bf)
    weight = (torch.randn(conv_dim, 4, generator=g, device=DEV) * 0.3).to(bf)
    window = torch.randn(rows + 3, p, conv_dim, 3, generator=g, device=DEV).to(bf)
    slot_ids = torch.randperm(slots_n, generator=g, device=DEV)[:rows].to(torch.int32)
    slot_ids[rows // 2] = -1  # a padded sequence: nothing of it is read or written
    window_rows = torch.randperm(rows + 3, generator=g, device=DEV)[:rows].to(torch.int32)
    x = proj[:, :conv_dim]

    def run(n_seqs, pg, win):
        monkeypatch.setattr(ctm, "_SEQS", n_seqs)
        return ctm.causal_conv1d_token_major(
            x, rows, pg[:, 5], weight, slot_ids, win, window_rows, -1, True, get_env_enable_pdl()
        )

    # a padded sequence's output rows are never written (torch.empty): compare the live ones
    keep = torch.repeat_interleave(slot_ids != -1, p)
    page_ref, win_ref = page.clone(), window.clone()
    ref = run(1, page_ref, win_ref)
    page_new, win_new = page.clone(), window.clone()
    out = run(seqs, page_new, win_new)
    torch.cuda.synchronize()
    assert torch.equal(out[keep], ref[keep]), "output"
    assert torch.equal(page_new, page_ref), "the advanced pool"
    assert torch.equal(win_new, win_ref), "the snapshots"


# ------------------------------------------------------------------------------ the tests ---

#: Qwen4's GDN layers sharing one stock state page slot.
QWEN4_GDN_LAYERS = 30


def _qwen4_chunk(k_heads, seqlens, initial, slots) -> dict:
    """A Qwen4 rank's chunked call: `k_heads` key and twice as many value heads of 128 (16 / 32 at
    tp1 and on a dep2 / dep4 rank, 8 / 16 at tp2 / tep2, 4 / 8 at tp4 / tep4), one layer's view of
    the bf16 30-layer state page at `slots`, a prefix view of a wider output buffer."""
    return dict(
        geometry=(k_heads, 2 * k_heads, K, V),
        seqlens=seqlens,
        slots=slots,
        page_layers=QWEN4_GDN_LAYERS,
        indices=tuple(_scattered(len(seqlens), slots)),
        pool_dtype=torch.bfloat16,
        output="slice",
        initial=initial,
        linear_gate=True,
    )


#: The Qwen4 ModelCores' chunked calls (the FP8 and the BF16 ModelCore make the same ones), each
#: at the slot count of a pool such a rank binds.
_QWEN4_CHUNK_CELLS = (
    Cell(
        why="Qwen4 tp1 16/32: one carried 2-token context, in place, 614 slots",
        spec=_qwen4_chunk(16, (2,), (True,), 614),
    ),
    Cell(
        why="Qwen4 tp1 16/32: one fresh 32768-token prompt, 3037 slots",
        spec=_qwen4_chunk(16, (32768,), (False,), 3037),
    ),
    Cell(
        why="Qwen4 tp1/dep2/dep4 16/32: 16 contexts of 256 (4096 rows), 3510 slots",
        spec=_qwen4_chunk(16, (256,) * 16, (True, False) * 8, 3510),
    ),
    Cell(
        why="Qwen4 tp1 16/32: 160 contexts of 51/52 (8192 rows), 614 slots",
        spec=_qwen4_chunk(16, (51,) * 128 + (52,) * 32, (True, False) * 80, 614),
    ),
    Cell(
        why="Qwen4 tp2/tep2 8/16: one fresh 8192-token chunk, 6786 slots",
        spec=_qwen4_chunk(8, (8192,), (False,), 6786),
    ),
    Cell(
        why="Qwen4 tp2/tep2 8/16: 16 contexts of 256 (4096 rows), 6786 slots",
        spec=_qwen4_chunk(8, (256,) * 16, (True, False) * 8, 6786),
    ),
    Cell(
        why="Qwen4 tp4/tep4 4/8: 4 contexts of 1024 (4096 rows), 11323 slots",
        spec=_qwen4_chunk(4, (1024,) * 4, (True, False) * 2, 11323),
    ),
    Cell(
        why="Qwen4 tp4/tep4 4/8: one carried 8192-token chunk, 11323 slots",
        spec=_qwen4_chunk(4, (8192,), (True,), 11323),
    ),
)

#: The shapes each ModelCore calls `flashinfer_chunk_gated_delta_rule` with beyond its own cells.
FLASHINFER_CHUNK_GATED_DELTA_RULE_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CHUNK_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CHUNK_CELLS,
}


def _qwen4_replay(path, n, k_heads, slots, steps) -> dict:
    """A Qwen4 rank's MTP3 verify (4 rows a request) over the bf16 30-layer state page at `slots`,
    `g` / `beta` as column views of the projection."""
    return dict(
        path=path,
        n=n,
        t=4,
        state_dtype=torch.bfloat16,
        H=k_heads,
        HV=2 * k_heads,
        history_size=HIST,
        slots=slots,
        page_layers=QWEN4_GDN_LAYERS,
        steps=steps,
        strided_gates=True,
    )


#: The Qwen4 verify batches the entry's own Qwen4 cells do not reach (the FP8 and the BF16
#: ModelCore make the same calls).
_QWEN4_REPLAY_CELLS = (
    Cell(
        why="Qwen4 tp1/dep2/dep4 16/32 small n=15 T=4: the largest in-kernel commit batch",
        spec=_qwen4_replay("small", 15, 16, 3510, 6),
    ),
    Cell(
        why="Qwen4 tp1 16/32 all_layer n=160 T=4: a 640-row verify, 614 slots",
        spec=_qwen4_replay("all_layer", 160, 16, 614, 4),
    ),
    Cell(
        why="Qwen4 tp2/tep2 8/16 small n=1 T=4: MTP3 verify at one request",
        spec=_qwen4_replay("small", 1, 8, 6786, 8),
    ),
    Cell(
        why="Qwen4 tp2/tep2 8/16 small n=8 T=4: the largest in-kernel commit batch",
        spec=_qwen4_replay("small", 8, 8, 6786, 6),
    ),
    Cell(
        why="Qwen4 tp2/tep2 8/16 all_layer n=16 T=4: the smallest partitioned batch",
        spec=_qwen4_replay("all_layer", 16, 8, 6786, 6),
    ),
    Cell(
        why="Qwen4 tp4/tep4 4/8 small n=4 T=4: the TP4 low-latency batch, 11323 slots",
        spec=_qwen4_replay("small", 4, 4, 11323, 6),
    ),
)

#: The shapes each ModelCore calls `gdn_cached_replay_cute` with beyond its own cells.
GDN_CACHED_REPLAY_CUTE_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_REPLAY_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_REPLAY_CELLS,
}

#: The Qwen4 ModelCores' MTP3 verify convs (4 rows a request, the producer's PDL wait): q|k|v of
#: the rank's `[q|k|v|z|a|b]` projection (conv 8192 of 12352 at tp1 and on a dep2 / dep4 rank,
#: 4096 of 6176 at tp2 / tep2, 2048 of 3088 at tp4 / tep4), one layer's view of the 30-layer
#: conv page (the FP8 and the BF16 ModelCore make the same calls).
_QWEN4_CONV_CELLS = tuple(
    Cell(
        why=f"Qwen4 {layouts} verify, {rows} request(s) x 4 rows, conv {conv} of {width}, PDL wait",
        spec=dict(
            rows=rows,
            p=4,
            wait=True,
            conv_dim=conv,
            proj_width=width,
            page_layers=QWEN4_GDN_LAYERS,
        ),
    )
    for layouts, rows, conv, width in (
        ("tp1/dep2/dep4", 1, 8192, 12352),
        ("tp1/dep2/dep4", 16, 8192, 12352),
        ("tp1", 160, 8192, 12352),
        ("tp2/tep2", 1, 4096, 6176),
        ("tp2/tep2", 16, 4096, 6176),
        ("tp4/tep4", 1, 2048, 3088),
        ("tp4/tep4", 4, 2048, 3088),
    )
)

#: The shapes each ModelCore calls `causal_conv1d_token_major` with beyond its own cells.
CAUSAL_CONV1D_TOKEN_MAJOR_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CONV_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CONV_CELLS,
}

#: Every Gated-DeltaNet entry with its cells and checker: `CASES` is each (entry, cell).
_ENTRIES = (
    (
        flashinfer_chunk_gated_delta_rule,
        certified_cells(
            flashinfer_chunk_gated_delta_rule, FLASHINFER_CHUNK_GATED_DELTA_RULE_TARGET_CELLS
        ),
        _check_flashinfer_chunk_gated_delta_rule,
    ),
    (
        _grc_op,
        certified_cells(_grc_op, GDN_CACHED_REPLAY_CUTE_TARGET_CELLS),
        _check_gdn_cached_replay_cute,
    ),
    (
        causal_conv1d_token_major,
        certified_cells(causal_conv1d_token_major, CAUSAL_CONV1D_TOKEN_MAJOR_TARGET_CELLS),
        _check_causal_conv1d_token_major,
    ),
)
CASES = [(op, check, cell) for op, cells, check in _ENTRIES for cell in cells]


@pytest.mark.parametrize(
    "entry,check,cell",
    CASES,
    ids=[f"{type(op).__name__}-{i}" for op, cells, _ in _ENTRIES for i in range(len(cells))],
)
def test_certified_cells(entry, check, cell, certifying) -> None:  # noqa: F811 — fixture by name
    """Every certified cell of every entry against the entry's own reference."""
    certifying(entry)
    check(cell)


@pytest.mark.parametrize("t", range(2, MAX_VERIFY_WIDTH + 1), ids=lambda t: f"T{t}")
def test_gdn_cached_replay_every_verify_width_is_the_recurrence(t) -> None:
    """The cached replay at every verify width over consecutive steps from warm histories with
    random acceptance, against its reference and the exact twin."""
    spec = _grc_rank_spec(
        "tep4", path="small", n=2, t=t, steps=6, layers=1, slots=24, strided_gates=True
    )
    cell = types.SimpleNamespace(why=f"tep4 small n=2 T={t}", spec=spec)
    bench = _ReplayBench(spec, seed=_seed(cell.why))
    try:
        _grc_drive(cell, bench)
    finally:
        bench.close()


#: `(id, helper, args)`: a launch the cells do not reach, against its plain launch.
_VARIANTS = (
    [("replay_graph-tep4-n1-pdl", _variant_replay_graph, (1, "small", "tep4", True))]
    + [("replay_graph-dep4-n16", _variant_replay_graph, (16, "all_layer", "dep4", False))]
    + [("replay_graph-q4-n4", _variant_replay_graph, (4, "small", "q4", False))]
    + [("replay_graph-q4-n16", _variant_replay_graph, (16, "all_layer", "q4", False))]
    + [(f"conv_seqs-{r}x{p}", _variant_conv_seqs, (r, p)) for r, p in ((37, 4), (128, 3))]
)


@pytest.mark.parametrize("helper,args", [v[1:] for v in _VARIANTS], ids=[v[0] for v in _VARIANTS])
def test_launch_variants_are_bitwise_the_plain_launch(helper, args, monkeypatch) -> None:
    """Launches no cell reaches, each bitwise its plain counterpart."""
    if helper is _variant_conv_seqs:
        helper(*args, monkeypatch=monkeypatch)
    else:
        helper(*args)
