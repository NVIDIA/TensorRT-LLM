# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dense_lt`` (measurement lever, default off): the BF16 dense projections on a fixed cuBLASLt algo.

Muse's self_attn (qkv+gate, o_proj) and the MoE pooler / unpooler are BF16 in the checkpoint, so a context pass runs
them through ``F.linear`` (cuBLAS heuristics: the 128x256 nvjet tile). Under the GB300 power cap the 256x256 tile of the
same kernel family does the same work in less energy (fewer operand bytes per FLOP), so the GPU holds a higher clock:
measured -2..-6% J per GEMM with all four GPUs capped. Every candidate of the family is bitwise
identical to ``F.linear`` for these shapes (same K order, no split-K; checked over M 256..16384), and the first call of
every projection shape is checked against the built-in path again here.

Off unless ``TRTLLM_DENSE_LT=1`` (on) or ``TRTLLM_DENSE_LT=ctl`` (on while the file ``TRTLLM_DENSE_LT_CTL`` holds ``1``;
read at most every 0.5 s; for A/B rounds in one server lifetime). ``TRTLLM_DENSE_LT_POLICY`` = comma list of
``NxK:min_rows`` (default: qkv+gate and pooler from 2,048 rows, o_proj from 8,192, unpooler not used).
"""

import ctypes
import glob
import os
import threading
import time

import torch

from tensorrt_llm.logger import logger

_ENV = os.environ.get("TRTLLM_DENSE_LT", "0")
_CTL = os.environ.get("TRTLLM_DENSE_LT_CTL", "")
_POLICY_STR = os.environ.get(
    "TRTLLM_DENSE_LT_POLICY", "18432x8192:2048,4096x8192:2048,8192x8192:8192"
)
_TILE_256x256 = int(os.environ.get("TRTLLM_DENSE_LT_TILE", "513"))
_WS_BYTES = 32 << 20


def _policy():
    out = {}
    for item in _POLICY_STR.split(","):
        item = item.strip()
        if not item:
            continue
        nk, rows = item.split(":")
        n, k = nk.lower().split("x")
        out[(int(n), int(k))] = int(rows)
    return out


POLICY = _policy()


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _Heur(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


_VP = ctypes.c_void_p


class _Lt:
    def __init__(self):
        cands = []
        try:
            import nvidia.cublas as _nc

            cands += glob.glob(
                os.path.join(os.path.dirname(_nc.__file__), "lib", "libcublasLt.so*")
            )
        except Exception:
            pass
        cands += glob.glob("/usr/local/cuda/lib64/libcublasLt.so*")
        self.lib = None
        for c in cands + ["libcublasLt.so"]:
            try:
                self.lib = ctypes.CDLL(c)
                self.path = c
                break
            except OSError:
                continue
        if self.lib is None:
            raise RuntimeError("dense_lt: no libcublasLt")
        self.h = _VP()
        self._ck(self.lib.cublasLtCreate(ctypes.byref(self.h)), "create")
        self.ws = {}
        self.desc = {}  # (M, N, K) -> (desc, A, B, C, algo, ws_size) or None
        self.algo = {}  # (N, K) -> _Algo or None
        self.one, self.zero = ctypes.c_float(1.0), ctypes.c_float(0.0)

    @staticmethod
    def _ck(rc, what):
        if rc != 0:
            raise RuntimeError(f"dense_lt {what} rc={rc}")

    def _layouts(self, M, N, K):
        L = self.lib
        desc = _VP()
        self._ck(L.cublasLtMatmulDescCreate(ctypes.byref(desc), 68, 0), "desc")
        ta, tb = ctypes.c_int32(1), ctypes.c_int32(0)
        self._ck(L.cublasLtMatmulDescSetAttribute(desc, 3, ctypes.byref(ta), 4), "transa")
        self._ck(L.cublasLtMatmulDescSetAttribute(desc, 4, ctypes.byref(tb), 4), "transb")
        A, B, C = _VP(), _VP(), _VP()
        self._ck(
            L.cublasLtMatrixLayoutCreate(
                ctypes.byref(A), 14, ctypes.c_uint64(K), ctypes.c_uint64(N), ctypes.c_int64(K)
            ),
            "A",
        )
        self._ck(
            L.cublasLtMatrixLayoutCreate(
                ctypes.byref(B), 14, ctypes.c_uint64(K), ctypes.c_uint64(M), ctypes.c_int64(K)
            ),
            "B",
        )
        self._ck(
            L.cublasLtMatrixLayoutCreate(
                ctypes.byref(C), 14, ctypes.c_uint64(N), ctypes.c_uint64(M), ctypes.c_int64(N)
            ),
            "C",
        )
        return desc, A, B, C

    def _tile(self, algo):
        buf, w = ctypes.c_uint64(0), ctypes.c_size_t(0)
        if (
            self.lib.cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(algo), 1, ctypes.byref(buf), ctypes.c_size_t(4), ctypes.byref(w)
            )
            != 0
        ):
            return None
        return int(buf.value) & 0xFFFFFFFF

    def pick(self, N, K):
        """The 256x256 algo for (N, K), from the heuristic list at M = 16,384 (None if absent)."""
        if (N, K) in self.algo:
            return self.algo[(N, K)]
        desc, A, B, C = self._layouts(16384, N, K)
        pref = _VP()
        self._ck(self.lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "pref")
        ws = ctypes.c_uint64(_WS_BYTES)
        self._ck(
            self.lib.cublasLtMatmulPreferenceSetAttribute(pref, 1, ctypes.byref(ws), 8), "prefws"
        )
        res = (_Heur * 16)()
        cnt = ctypes.c_int()
        self._ck(
            self.lib.cublasLtMatmulAlgoGetHeuristic(
                self.h, desc, A, B, C, C, pref, 16, res, ctypes.byref(cnt)
            ),
            "heur",
        )
        chosen = None
        for i in range(cnt.value):
            if res[i].state == 0 and self._tile(res[i].algo) == _TILE_256x256:
                chosen = _Algo()
                ctypes.memmove(
                    ctypes.byref(chosen), ctypes.byref(res[i].algo), ctypes.sizeof(_Algo)
                )
                break
        self.algo[(N, K)] = chosen
        logger.info(
            f"[dense_lt] ({N}, {K}): 256x256 algo {'found' if chosen is not None else 'NOT found'} "
            f"among {cnt.value} heuristics ({self.path})"
        )
        return chosen

    def plan(self, M, N, K):
        key = (M, N, K)
        if key in self.desc:
            return self.desc[key]
        algo = self.pick(N, K)
        out = None
        if algo is not None:
            desc, A, B, C = self._layouts(M, N, K)
            res = _Heur()
            rc = self.lib.cublasLtMatmulAlgoCheck(
                self.h, desc, A, B, C, C, ctypes.byref(algo), ctypes.byref(res)
            )
            if rc == 0 and res.state == 0 and res.workspaceSize <= _WS_BYTES:
                out = (desc, A, B, C, algo, int(res.workspaceSize))
        self.desc[key] = out
        return out

    def gemm(self, x2, w, p):
        desc, A, B, C, algo, wsz = p
        dev = x2.device
        ws = self.ws.get(dev.index)
        if ws is None:
            ws = self.ws[dev.index] = torch.empty(_WS_BYTES, dtype=torch.uint8, device=dev)
        y = torch.empty(x2.shape[0], w.shape[0], dtype=torch.bfloat16, device=dev)
        rc = self.lib.cublasLtMatmul(
            self.h,
            desc,
            ctypes.byref(self.one),
            _VP(w.data_ptr()),
            A,
            _VP(x2.data_ptr()),
            B,
            ctypes.byref(self.zero),
            _VP(y.data_ptr()),
            C,
            _VP(y.data_ptr()),
            C,
            ctypes.byref(algo),
            _VP(ws.data_ptr()),
            ctypes.c_size_t(wsz),
            _VP(torch.cuda.current_stream(dev).cuda_stream),
        )
        if rc != 0:
            raise RuntimeError(f"dense_lt matmul rc={rc}")
        return y


_LT = None
_STATE = {
    "on": _ENV == "1",
    "t": 0.0,
    "calls": 0,
    "lt": 0,
    "checked": set(),
    "bad": set(),
    "t_log": 0.0,
}
_LOCK = threading.Lock()


def _enabled():
    if _ENV == "1":
        return True
    if _ENV != "ctl" or not _CTL:
        return False
    now = time.monotonic()
    if now - _STATE["t"] > 0.5:
        _STATE["t"] = now
        try:
            with open(_CTL) as f:
                _STATE["on"] = f.read().strip()[:1] == "1"
        except OSError:
            _STATE["on"] = False
    return _STATE["on"]


def maybe_install():
    """Wrap the built-in ``UnquantizedLinearMethod.apply`` when ``TRTLLM_DENSE_LT`` is ``1`` or ``ctl``."""
    if _ENV not in ("1", "ctl"):
        return False
    from tensorrt_llm._torch.modules import linear as _linear_mod

    cls = _linear_mod.UnquantizedLinearMethod
    if getattr(cls, "_dense_lt_wrapped", False):
        return True
    orig = cls.apply

    def apply(self, module, input, bias):
        global _LT
        w = module.weight
        if (
            bias is not None
            or input.dtype != torch.bfloat16
            or w.dtype != torch.bfloat16
            or not input.is_cuda
        ):
            return orig(self, module, input, bias)
        N, K = w.shape
        rows_min = POLICY.get((N, K))
        if rows_min is None or input.shape[-1] != K:
            return orig(self, module, input, bias)
        M = input.numel() // K
        if M < rows_min or (N, K) in _STATE["bad"] or not _enabled():
            return orig(self, module, input, bias)
        with _LOCK:
            if _LT is None:
                _LT = _Lt()
        p = _LT.plan(M, N, K)
        if p is None:
            return orig(self, module, input, bias)
        x2 = input.reshape(M, K)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        y = _LT.gemm(x2, w, p)
        if (N, K) not in _STATE["checked"]:
            ref = orig(self, module, input, bias).reshape(M, N)
            ok = bool(torch.equal(y, ref))
            _STATE["checked"].add((N, K))
            logger.info(
                f"[dense_lt] first call ({M}, {N}, {K}): bitwise vs built-in {'OK' if ok else 'MISMATCH'}"
            )
            if not ok:
                _STATE["bad"].add((N, K))
                return ref.reshape(*input.shape[:-1], N)
        _STATE["lt"] += 1
        now = time.monotonic()
        if now - _STATE["t_log"] > 60:
            _STATE["t_log"] = now
            logger.info(f"[dense_lt] calls on the 256x256 algo so far: {_STATE['lt']}")
        return y.reshape(*input.shape[:-1], N)

    cls.apply = apply
    cls._dense_lt_wrapped = True
    logger.info(
        f"[dense_lt] installed (mode {_ENV}, ctl {_CTL or '-'}, policy {sorted(POLICY.items())})"
    )
    return True
