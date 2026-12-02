# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate-and-fallback entry points for the dense FP8 / BF16 linears at decode and mid batch sizes (M 9..128).

Every entry point returns None when it does not apply; the caller then runs its existing path unchanged. Row counts
M <= 8 always return None: TRT-LLM's native low-M kernels keep them (csa2_mxfp8_low_m_gemm / csa2_qnorm_low_m_gemm /
LowMWOProjection / fp8_shared_decode / small_n_gemv), which were tuned in TRT-LLM's own 40-layer PDL chains.

  AttnProjections (build_attention_projections(module), once per CSA2 attention after load):
    project_inputs(x, want_index_query) -> (qr, q, swa, index_query | None) | None     M 9..128
        M <= 32: wq_a split-K GEMV + reduce+q_norm (one launch at split > 1) -> qr; wq_b (and index_wq_b) GEMVs on
                 qr (activation quant in their prologue); wkv GEMV on x. 4-5 launches, no quantize launches.
        M 33..128: x quantized once (swizzled scales) for wq_a and wkv; q_norm's launch also writes wq_b's codes;
                 each GEMM on its mm_arms arm (cuDNN / CUTLASS tactic / race-fixed b12x).
    project_output(output, positions) -> o_b_proj output (all-reduced as o_b_proj would) | None     M 9..128
        TRT-LLM's inverse RoPE (mla_rope_inplace) in place, grouped wo_a with o's 1x32 quant in the prologue (T <= 32)
        or quant_act + MX GEMM (T > 32), then wo_b (split-K GEMV at M <= 32, quant + arm above), then
        o_b_proj.all_reduce exactly as LowMWOProjection does (o_b_proj(o_lora) when its forward is not plain).
  SharedExpertProjection (build_shared_expert(gated_mlp)):
    __call__(x) -> unscaled shared-expert output | None     M 9..128
        M <= 32: w1 / w3 split-K with swiglu folded into the reduce (one dual launch at M <= 16), w2 split-K.
        M 33..128: x quantized once for w1 / w3, swiglu's launch writes w2's codes, GEMMs on their arms.
  linear_bf16_decode(x, weight) -> BF16 | None     M 9..16 at (32, 5120) / (128, 512) (indexer weights_proj / wk)
  linear_fp8(x, lin) -> BF16 | None                 generic: split-K at M 9..32, quant + arm at 33..128
  engram_wkv_prefill(kv_proj, x) -> BF16 | None     prefill: the Engram WKV [25600, 6144] on the persistent MXFP8
                                                    GEMM (mxfp8_ws) at the M of mxfp8_ws.MXFP8_WS_ARMS (2049..2112)

CUDA graphs: every builder warms (compiles Triton variants for the M classes, resolves the M = 128 FlashInfer arms,
allocates the split-K counter pool) eagerly; while capturing, an entry point accepts only row counts it already ran
eagerly (TRT-LLM's graph runner warms each batch size before capturing it), so nothing compiles, resolves or
allocates the counter pool inside a capture.
"""

from __future__ import annotations

import torch

from . import linear_bf16_smallm as _lbs
from . import linear_epi as _epi
from . import linear_fp8_smallm as _lsm
from . import mm_arms as _arms
from . import mxfp8_ws as _ws
from . import wo_a_smallm as _woa
from .elementwise import rmsnorm_fp8_swz, swiglu_fp8_swz
from .quant import quant_act
from .weights import Fp8Weight, from_block128, from_mxfp8, wo_a_weight

MIN_M = 9  # M <= 8: TRT-LLM's native low-M paths
SMALLM_MAX = 32  # split-K Triton range (engine SMALLM_MAX / EPI_MAX_T)
MIDM_MAX = 128  # FlashInfer arm range (engine MIDM_MAX; the M = 128 decode graph bucket)
WO_MAX_M = 128  # wo_a's mid kernel serves up to 1023 rows in the engine; kept to the decode range here
WARM_MS = (MIN_M, 16, 17, 32, 33, MIDM_MAX)  # Triton int-specialization classes x BM, plus the arm graph bucket


def _sm120() -> bool:
    try:
        from tensorrt_llm._utils import get_sm_version

        return get_sm_version() == 120
    except Exception:  # noqa: BLE001
        return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def mm_codes(xq: torch.Tensor, xs: torch.Tensor, lin: Fp8Weight) -> torch.Tensor:
    """GEMM on already-quantized activations (E4M3 codes + flat swizzled scales): the mm_arms arm when one serves
    this signature, else TRT-LLM's flashinfer_mm_mxfp8 (same operands; CUTLASS above M = 32)."""
    out = _arms.mm(xq, xs, lin.weight, lin.scale_swz)
    if out is None:
        out = torch.ops.trtllm.flashinfer_mm_mxfp8(xq, xs, lin.weight, lin.scale_swz, torch.bfloat16)
    return out


def linear_fp8(x: torch.Tensor, lin: Fp8Weight) -> torch.Tensor | None:
    """x [M, K] BF16 -> x @ W^T BF16 [M, N] for MIN_M <= M <= MIDM_MAX, else None."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] != lin.k:
        return None
    m = x.shape[0]
    if MIN_M <= m <= SMALLM_MAX and _lsm.supported(lin.weight, lin.scale32):
        return _lsm.linear_fp8_smallm(x.contiguous(), lin.weight, lin.scale32)
    if SMALLM_MAX < m <= MIDM_MAX and lin.scale_swz is not None and lin.k % 32 == 0:
        xq, xs = quant_act(x, swizzle=True)
        return mm_codes(xq, xs, lin)
    return None


# ---- CSA2 attention input / output projections --------------------------------------------------------------------


def _plain_rmsnorm(norm) -> bool:
    return not (
        getattr(norm, "use_gemma", False)
        or getattr(norm, "use_cuda_tile", False)
        or getattr(norm, "nvfp4_scale", None) is not None
        or getattr(norm, "return_hp_output", False)
    ) and getattr(norm, "weight", None) is not None


class AttnProjections:
    """The CSA2 attention's MXFP8 projections on the ported kernels (built from the live parameters)."""

    def __init__(self, module) -> None:
        if module.projection_quantization != "mxfp8" or module._wq_a_wkv is None:
            raise ValueError("needs native MXFP8 projections with the fused wq_a||wkv weight")
        if not _plain_rmsnorm(module.q_norm):
            raise ValueError("q_norm is not a plain RMSNorm")
        a_w, a_s = module._wq_a_wkv
        fused = from_mxfp8(a_w, a_s)
        self.q_rank = module.wq_a.weight.shape[0]
        if self.q_rank % 128:
            raise ValueError("wq_a rows must align to 128 to split the fused weight")
        self.wq_a = fused.rows(0, self.q_rank)
        self.wkv = fused.rows(self.q_rank, fused.n)
        self.wq_b = from_mxfp8(module.wq_b.weight, module.wq_b.weight_scale)
        self.index_wq_b = None
        if hasattr(module, "index_wq_b"):
            self.index_wq_b = from_mxfp8(module.index_wq_b.weight, module.index_wq_b.weight_scale)
        for lin in (self.wq_a, self.wkv, self.wq_b, self.index_wq_b):
            if lin is not None and (lin.scale_swz is None or not _lsm.supported(lin.weight, lin.scale32)):
                raise ValueError("a projection weight is not served by the split-K kernel")
        self.q_norm_w = module.q_norm.weight
        self.eps = float(module.q_norm.variance_epsilon)
        # output side: grouped wo_a (128x128-requantized, power-of-two scales) + o_b_proj (native MXFP8)
        self.wo_a = None
        self.wo_b = None
        self.o_b_proj = module.o_b_proj
        self.direct_wo_b = False
        block = getattr(module, "_o_a_proj_block_scale", None)
        if (
            getattr(module, "_o_a_fp8_block128", False)
            and block is not None
            and module.o_a_proj.dtype == torch.float8_e4m3fn
            and not module.inverse_rotary_emb.is_neox
        ):
            self.wo_a = wo_a_weight(module.o_a_proj, block)
            self.groups = module.o_a_proj.shape[0]
            self.group_width = module.o_a_proj.shape[2]
            self.heads = module.num_heads_tp
            self.head_dim = module.qk_head_dim
            self.nope_dim = module.qk_nope_head_dim
            self.rope_dim = module.qk_rope_head_dim
            self.cos_sin = module.inverse_rotary_emb.rotary_cos_sin
            if self.heads * self.head_dim != self.groups * self.group_width:
                raise ValueError("heads * head_dim != groups * group_width")
            from ...attention.lowm_wo import _direct_wo_b_supported

            lin = self.o_b_proj
            if _direct_wo_b_supported(lin) and lin.weight_scale.dim() == 1 and lin.weight.is_contiguous():
                if lin.weight.shape[1] == self.wo_a.n:
                    self.wo_b = from_mxfp8(lin.weight, lin.weight_scale)
                    self.direct_wo_b = True
        self._seen_in: set = set()
        self._seen_out: set = set()

    # -- inputs --------------------------------------------------------------------------------------------------

    def accepts_inputs(self, x: torch.Tensor, want_index_query: bool) -> bool:
        if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] != self.wq_a.k:
            return False
        m = x.shape[0]
        if not MIN_M <= m <= MIDM_MAX:
            return False
        if want_index_query and self.index_wq_b is None:
            return False
        return not _capturing() or m in self._seen_in

    def project_inputs(self, x: torch.Tensor, want_index_query: bool):
        """(qr [M, q_rank], q [M, heads*dim], swa [M, head_dim], index_query [M, idx_heads*idx_dim] or None), all
        BF16 contiguous, or None. index_query is the raw index_wq_b(qr) (no RoPE), as _project_inputs returns it."""
        if not self.accepts_inputs(x, want_index_query):
            return None
        x = x.contiguous()
        m = x.shape[0]
        index_query = None
        if m <= SMALLM_MAX:
            qr = _epi.linear_fp8_rmsnorm(x, self.wq_a.weight, self.wq_a.scale32, self.q_norm_w, self.eps)
            q = _lsm.linear_fp8_smallm(qr, self.wq_b.weight, self.wq_b.scale32)
            if want_index_query:
                index_query = _lsm.linear_fp8_smallm(qr, self.index_wq_b.weight, self.index_wq_b.scale32)
            swa = _lsm.linear_fp8_smallm(x, self.wkv.weight, self.wkv.scale32)
        else:
            xq, xs = quant_act(x, swizzle=True)
            a = mm_codes(xq, xs, self.wq_a)
            qr, qq, qs = rmsnorm_fp8_swz(a, self.q_norm_w, self.eps)
            q = mm_codes(qq, qs, self.wq_b)
            if want_index_query:
                index_query = mm_codes(qq, qs, self.index_wq_b)
            swa = mm_codes(xq, xs, self.wkv)
        if not _capturing():
            self._seen_in.add(m)
        return qr, q, swa, index_query

    # -- output --------------------------------------------------------------------------------------------------

    def accepts_output(self, output: torch.Tensor) -> bool:
        if self.wo_a is None or output.dtype != torch.bfloat16 or not output.is_contiguous():
            return False
        m = output.shape[0]
        if not MIN_M <= m <= WO_MAX_M or output.numel() != m * self.heads * self.head_dim:
            return False
        grouped = output.view(m, self.groups, self.group_width)
        if not _woa.supported(grouped, self.wo_a.weight, self.wo_a.scale32, self.groups):
            return False
        return not _capturing() or m in self._seen_out

    def o_lora(self, output: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """wo_a(inverse_rope(output)) [M, groups * rank] BF16; ``output`` is rotated IN PLACE."""
        m = output.shape[0]
        torch.ops.trtllm.mla_rope_inplace(
            output.view(m, self.heads, self.head_dim),
            positions.reshape(-1),
            self.cos_sin,
            self.heads,
            self.nope_dim,
            self.rope_dim,
            True,
            False,
        )
        return _woa.qdq_wo_a_smallm(
            output.view(m, self.groups, self.group_width), self.wo_a.weight, self.wo_a.scale32, self.groups
        )

    def _wo_b_mm(self, o_lora: torch.Tensor) -> torch.Tensor:
        y = linear_fp8(o_lora, self.wo_b)
        assert y is not None
        return y

    def project_output(self, output: torch.Tensor, positions: torch.Tensor):
        """o_b_proj(o_a_proj(inverse_rope(output))) [M, hidden] (all-reduced as o_b_proj does), or None. Every gate
        is checked before ``output`` is rotated in place, so a None leaves it untouched."""
        if not self.accepts_output(output):
            return None
        m = output.shape[0]
        o_lora = self.o_lora(output, positions)
        if self.direct_wo_b and not self._symmetric_window_output():
            result = self._wo_b_mm(o_lora)
            if self.o_b_proj.reduce_output:
                result = self.o_b_proj.all_reduce(result)
        else:
            result = self.o_b_proj(o_lora)
        if not _capturing():
            self._seen_out.add(m)
        return result

    def _symmetric_window_output(self) -> bool:
        lin = self.o_b_proj
        return bool(
            lin.reduce_output
            and getattr(lin.quant_method, "supports_nccl_symmetric_memory_window_output", False)
            and lin.all_reduce.uses_nccl_symmetric_memory_window()
        )

    # -- warmup --------------------------------------------------------------------------------------------------

    def warmup(self, device, ms=WARM_MS) -> None:
        """Eager, before any capture: compile / resolve every path for ``ms`` (no collectives are issued)."""
        if _capturing():
            return
        _lsm.ensure_counter_pool(device)
        for m in ms:
            x = torch.zeros((m, self.wq_a.k), dtype=torch.bfloat16, device=device)
            for want in (False, True) if self.index_wq_b is not None else (False,):
                self.project_inputs(x, want)
            if self.wo_a is not None and m <= WO_MAX_M:
                out = torch.zeros((m, self.heads * self.head_dim), dtype=torch.bfloat16, device=device)
                pos = torch.zeros((m,), dtype=torch.int32, device=device)
                if self.accepts_output(out):
                    o_lora = self.o_lora(out, pos)
                    if self.direct_wo_b:
                        self._wo_b_mm(o_lora)
                    self._seen_out.add(m)
        torch.cuda.synchronize(device)


def build_attention_projections(module, warmup: bool = True):
    """AttnProjections for a CSA2 attention module (SM120, native MXFP8, fused wq_a||wkv), or None. Call eagerly
    after load_weights (fuse_shared_input_projections must have run), outside any capture."""
    if _capturing() or not _sm120():
        return None
    try:
        proj = AttnProjections(module)
        if warmup:
            proj.warmup(module.wq_a.weight.device)
        return proj
    except Exception as e:  # noqa: BLE001  (optional kernels: the module keeps its paths)
        try:
            from tensorrt_llm.logger import logger

            logger.warning_once(f"dsv41 ops.linear attention projections unavailable ({e!r})", key="dsv41_linear_attn")
        except Exception:  # noqa: BLE001
            pass
        return None


# ---- shared expert ------------------------------------------------------------------------------------------------


class SharedExpertProjection:
    """GatedMLP (FP8 128x128 block scales, plain SwiGLU) on the ported kernels: unscaled [M, hidden] output."""

    def __init__(self, se) -> None:
        gu, dn = se.gate_up_proj, se.down_proj
        if getattr(se, "split_gate_up", False) or se.activation is not torch.nn.functional.silu:
            raise ValueError("needs the fused gate_up projection and SiLU")
        if hasattr(se, "_is_plain_swiglu") and not se._is_plain_swiglu():
            raise ValueError("needs plain SwiGLU (alpha / beta unset)")
        for lin in (gu, dn):
            if not getattr(lin, "has_fp8_block_scales", False) or lin.bias is not None:
                raise ValueError("needs bias-free FP8 block-scale projections")
        two_i, hidden = gu.weight.shape
        n_out, inter = dn.weight.shape
        if two_i != 2 * inter or n_out != hidden or inter % 128:
            raise ValueError(f"unsupported shared-expert shapes {tuple(gu.weight.shape)} / {tuple(dn.weight.shape)}")
        gate_up = from_block128(gu.weight, gu.weight_scale, with_swizzled=True)
        self.w1 = gate_up.rows(0, inter)
        self.w3 = gate_up.rows(inter, 2 * inter)
        self.w2 = from_block128(dn.weight, dn.weight_scale, with_swizzled=True)
        for lin in (self.w1, self.w3, self.w2):
            if not _lsm.supported(lin.weight, lin.scale32) or lin.scale_swz is None:
                raise ValueError("a shared-expert weight is not served by the split-K kernel")
        self.limit = getattr(se, "swiglu_limit", None)
        self.hidden = hidden
        self._seen: set = set()

    def accepts(self, x: torch.Tensor) -> bool:
        if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] != self.hidden:
            return False
        m = x.shape[0]
        return MIN_M <= m <= MIDM_MAX and (not _capturing() or m in self._seen)

    def __call__(self, x: torch.Tensor):
        if not self.accepts(x):
            return None
        x = x.contiguous()
        m = x.shape[0]
        if m <= SMALLM_MAX:
            h = _epi.linear_fp8_swiglu(
                x, self.w1.weight, self.w1.scale32, self.w3.weight, self.w3.scale32, self.limit
            )
            y = _lsm.linear_fp8_smallm(h, self.w2.weight, self.w2.scale32)
        else:
            xq, xs = quant_act(x, swizzle=True)
            g = mm_codes(xq, xs, self.w1)
            u = mm_codes(xq, xs, self.w3)
            hq, hs = swiglu_fp8_swz(g, u, self.limit)
            y = mm_codes(hq, hs, self.w2)
        if not _capturing():
            self._seen.add(m)
        return y

    def warmup(self, device, ms=WARM_MS) -> None:
        if _capturing():
            return
        _lsm.ensure_counter_pool(device)
        for m in ms:
            self(torch.zeros((m, self.hidden), dtype=torch.bfloat16, device=device))
        torch.cuda.synchronize(device)


def build_shared_expert(se, warmup: bool = True):
    """SharedExpertProjection for a GatedMLP shared expert (SM120, FP8 block scales), or None."""
    if _capturing() or not _sm120() or se is None:
        return None
    try:
        proj = SharedExpertProjection(se)
        if warmup:
            proj.warmup(se.gate_up_proj.weight.device)
        return proj
    except Exception as e:  # noqa: BLE001
        try:
            from tensorrt_llm.logger import logger

            logger.warning_once(f"dsv41 ops.linear shared expert unavailable ({e!r})", key="dsv41_linear_shared")
        except Exception:  # noqa: BLE001
            pass
        return None


# ---- BF16 indexer projections ---------------------------------------------------------------------------------------

_BF16_SEEN: set = set()


def linear_bf16_decode(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """x [M, K] BF16 @ weight [N, K]^T BF16 -> [M, N] BF16 for MIN_M <= M <= 16 at the tuned (N, K) (indexer
    weights_proj (32, 5120), wk (128, 512)), else None (TRT-LLM's small_n_linear / F.linear)."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return None
    m, k = x.shape
    n = weight.shape[0]
    if m < MIN_M or not _lbs.served(m, n, k) or weight.shape[1] != k or not weight.is_contiguous():
        return None
    key = (x.device.index, m, n, k)
    if _capturing() and key not in _BF16_SEEN:
        return None
    out = _lbs.linear_bf16_smallm(x.contiguous(), weight)
    if not _capturing():
        _BF16_SEEN.add(key)
    return out


# ---- prefill: the Engram WKV on the persistent MXFP8 GEMM (mxfp8_ws, czie landing 430) ------------------------------

_WS_WEIGHT_ATTR = "_czie_mxfp8_ws_weight"  # kv_proj attribute: Fp8Weight (raw 32x32 scales) or None (not eligible)


def _ws_weight(kv_proj) -> Fp8Weight | None:
    """kv_proj's E4M3 weight with raw 32x32 scales recovered from its live swizzled 1x32 scales (cached on the
    module; built on the first eligible eager call, 150 KiB at [25600, 6144]), or None when the Linear is not on
    the compiled MXFP8 path (its dequant reference path would not be bitwise this GEMM)."""
    if hasattr(kv_proj, _WS_WEIGHT_ATTR):
        return getattr(kv_proj, _WS_WEIGHT_ATTR)
    lin = None
    try:
        from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod

        method = getattr(kv_proj, "quant_method", None)
        weight = getattr(kv_proj, "weight", None)
        scale = getattr(kv_proj, "weight_scale", None)
        if (
            isinstance(method, MXFP8LinearMethod)
            and getattr(method, "use_cutlass", False)
            and getattr(kv_proj, "bias", None) is None
            and getattr(kv_proj, "dtype", None) == torch.bfloat16
            and weight is not None
            and scale is not None
            and scale.dim() == 1
        ):
            lin = from_mxfp8(weight, scale)
    except Exception as e:  # noqa: BLE001  (not 32x32 block-scaled, unexpected layout: keep the Linear)
        try:
            from tensorrt_llm.logger import logger

            logger.warning_once(f"dsv41 ops.linear mxfp8_ws engram wkv unavailable ({e!r})", key="dsv41_linear_ws")
        except Exception:  # noqa: BLE001
            pass
        lin = None
    setattr(kv_proj, _WS_WEIGHT_ATTR, lin)
    return lin


def engram_wkv_prefill(kv_proj, x: torch.Tensor) -> torch.Tensor | None:
    """kv_proj(x) for the replicated Engram WKV (EngramFp8Projection, native MXFP8 [N, K]) on mxfp8_ws where
    MXFP8_WS_ARMS lists (M, N, K) (engram wkv: M 2049..2112), else None (the caller runs kv_proj).

    The activation is quantized by the Linear's own op (mxfp8_quantize(x, True)), so only the GEMM changes: exact
    against FlashInfer mm_mxfp8's CUTLASS / b12x arms (one FP32 chain in ascending K, BF16 RNE). Eager only (prefill
    rows are never captured); no collective; a static function of (M, N, K), so every TP rank takes the same branch."""
    if not _ws.ON or x.dtype != torch.bfloat16 or x.dim() < 2:
        return None
    weight = getattr(kv_proj, "weight", None)
    if weight is None or weight.dim() != 2 or x.shape[-1] != weight.shape[1]:
        return None
    x2 = x.reshape(-1, x.shape[-1])
    n, k = weight.shape
    if _ws.arm(x2.shape[0], n, k) is None or _capturing() or not _sm120() or not _ws.available():
        return None
    lin = _ws_weight(kv_proj)
    if lin is None or lin.weight.data_ptr() != weight.data_ptr():
        return None
    xq, xs = torch.ops.trtllm.mxfp8_quantize(x2.contiguous(), True)
    out = _ws.mm_served(xq, xs, lin.weight, lin.scale32)
    if out is None:
        return None
    return out.view(*x.shape[:-1], n)
