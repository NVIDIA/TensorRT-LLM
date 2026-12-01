# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Race-free b12x MXFP8 dense GEMM (FlashInfer CuTe DSL, SM120): sha-checked patch-on-load.

Port of cz-inference-engine recipes/deepseek_v41/kernels/b12x_mxfp8_fixed.py (idea 314). Upstream:
flashinfer/gemm/kernels/dense_blockscaled_gemm_sm120_b12x.py (NVIDIA, BSD-3-Clause) driven by
flashinfer/gemm/gemm_mm_mxfp8_cute_dsl.py (FlashInfer team, Apache-2.0). This module does not copy them: it reads
the INSTALLED kernel module, checks its FlashInfer version and the file's sha256 against KNOWN_KERNEL_SHA256 (the exact
files the fix was derived and verified on), applies the textual patch below, loads the patched copy under its own
module name and builds a B12xMxfp8GemmRunner on it with its own kernel cache. site-packages is never written.
Any mismatch (a FlashInfer version or file not in the table, a patch anchor missing) makes fixed_runner() return None
and callers keep their race-free fallback (mm_arms: CUTLASS / cuDNN arms; TRT-LLM's flashinfer_mm_mxfp8 otherwise).

FlashInfer version: the engine verified FlashInfer 0.7.3. TensorRT-LLM pins flashinfer-python==0.7.2
(requirements.txt), whose kernel file has not been checked: with 0.7.2 installed this module is unavailable until
its sha is added to KNOWN_KERNEL_SHA256 after (1) ``diagnose()`` reports every anchor applies once and (2) the
race check (tests: concurrent copy stream, 30 calls per tile, bitwise) passes on the patched 0.7.2 kernel.

THE HAZARD (DenseGemmKernel.kernel, MMA-warp mainloop, the k-tile loop and the hoisted last k-tile):

    if k_block_idx == num_k_blocks - 1:
        mainloop_pipeline.consumer_release(mainloop_consumer_state)   # <- stage handed back here
        ...
    for _mt / _nt: cute.gemm(mma_atom, acc, tCrA[.., k_block_idx], tCrB[.., k_block_idx], acc)

The stage is released BEFORE the MMAs of its last k-block, whose A/B fragments come from ldmatrix reads of that
stage not yet consumed. The TMA warp refills the stage (async-proxy writes) with the k-tile ab_stage ahead; nothing
orders the outstanding generic-proxy smem reads before those writes, so when the refill lands first the last
k-block of a k-tile multiplies the NEXT stage's data: tile-shaped errors of 10..2e5 BF16 ulps, only when timing
shifts (a concurrent memory-bound stream, or a second GEMM). 128x128 compiles with ab_stage == 1 (clean).
Engine isolation trials (job 1982, M=128 N=2304 K=5120, 60 calls beside a 4 x 256 MB copy stream): stock 16x128
50/60, 32x128 20/60, 64x64 14/60 differ; with the fix 0/60 everywhere (solo bitwise the stock kernel's, same time).
NOTE for TRT-LLM: flashinfer_mm_mxfp8's SM12x small-M dispatch runs the stock b12x 16x64 / 16x128 tiles at M <= 32
(multi-stage), i.e. exposed to this hazard whenever another stream runs concurrently (e.g. the CSA2 aux stream).

THE FIX (PATCHES): a separate release state; the stage is released after the MMAs of its last k-block (CUTLASS's
smem_pipe_release pattern), preceded by fence.proxy.async.shared::cta. Kernels with ab_stage == 1 keep the release
where it was (a late release deadlocks one stage) with the proxy fence in front. Every MMA, operand and K order is
unchanged, so outputs are bitwise the stock kernel's for every tactic.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
import tempfile

KMOD = "flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x"
RMOD = "flashinfer.gemm.gemm_mm_mxfp8_cute_dsl"
# FlashInfer version -> sha256 of its dense_blockscaled_gemm_sm120_b12x.py on which PATCHES were verified.
KNOWN_KERNEL_SHA256 = {
    "0.7.3": "6739702e27afad21767b71024678b35c6892e3f9c74aaff375fb3f6734399f86",  # engine job 1947 artifact
}
CACHE_DIR = os.path.join(tempfile.gettempdir(), "trtllm_dsv41_b12x_fixed")

_FENCE = 'cute.arch.fence_proxy("async.shared", space="cta")'

PATCHES = (
    # 1. a release state beside the consumer state
    (
        """        mainloop_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.ab_stage
        )
""",
        """        mainloop_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.ab_stage
        )
        # race fix: stages are released through their own state, after their last k-block's MMAs
        mainloop_release_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.ab_stage
        )
""",
    ),
    # 2. k-tile loop: no early release at the stage switch (ab_stage > 1) ...
    (
        """                        if k_block_idx == num_k_blocks - 1:
                            mainloop_pipeline.consumer_release(mainloop_consumer_state)
                            mainloop_consumer_state.advance()

                            peek_ab_full_status = cutlass.Boolean(1)
""",
        f"""                        if k_block_idx == num_k_blocks - 1:
                            if cutlass.const_expr(self.ab_stage == 1):
                                # one stage: the next k-tile can only land after this release, so it
                                # stays here (a late release would deadlock); the proxy fence orders
                                # the stage's generic-proxy reads before the refill's TMA writes
                                {_FENCE}
                                mainloop_pipeline.consumer_release(mainloop_release_state)
                                mainloop_release_state.advance()
                            mainloop_consumer_state.advance()

                            peek_ab_full_status = cutlass.Boolean(1)
""",
    ),
    # 3. ... release after the last k-block's MMAs (its ldmatrix results are consumed by now)
    (
        """                                    accumulators[None, _mt, _nt],
                                )
                        cute.copy(
                            smem_tiled_copy_A,
                            tCsA_p[None, None, k_block_next],
""",
        f"""                                    accumulators[None, _mt, _nt],
                                )
                        if k_block_idx == num_k_blocks - 1:
                            if cutlass.const_expr(self.ab_stage > 1):
                                {_FENCE}
                                mainloop_pipeline.consumer_release(mainloop_release_state)
                                mainloop_release_state.advance()
                        cute.copy(
                            smem_tiled_copy_A,
                            tCsA_p[None, None, k_block_next],
""",
    ),
    # 4. hoisted last k-tile: release after the MMAs (nothing waits in between, any stage count)
    (
        """                    if k_block_idx == num_k_blocks - 1:
                        mainloop_pipeline.consumer_release(mainloop_consumer_state)
                        mainloop_consumer_state.advance()

                    if k_block_next > 0:
""",
        """                    if k_block_idx == num_k_blocks - 1:
                        mainloop_consumer_state.advance()

                    if k_block_next > 0:
""",
    ),
    (
        """                                accumulators[None, _mt, _nt],
                            )
                if cutlass.const_expr(self.enable_iket):
                    iket.range_pop()
""",
        f"""                                accumulators[None, _mt, _nt],
                            )
                    if k_block_idx == num_k_blocks - 1:
                        {_FENCE}
                        mainloop_pipeline.consumer_release(mainloop_release_state)
                        mainloop_release_state.advance()
                if cutlass.const_expr(self.enable_iket):
                    iket.range_pop()
""",
    ),
)

_STATE: dict = {}


def _log(msg: str) -> None:
    try:
        from tensorrt_llm.logger import logger

        logger.warning(f"[dsv41 b12x_mxfp8_fixed] {msg}")
    except Exception:  # noqa: BLE001  (no TRT-LLM logger: stay silent)
        pass


def flashinfer_version() -> str | None:
    try:
        import flashinfer

        return str(getattr(flashinfer, "__version__", None))
    except Exception:  # noqa: BLE001
        return None


def _kernel_source() -> tuple[str, bytes]:
    kmod = importlib.import_module(KMOD)
    with open(kmod.__file__, "rb") as f:
        return kmod.__file__, f.read()


def _apply(src: str, fence: bool = True) -> str:
    for old, new in PATCHES:
        if src.count(old) != 1:
            raise RuntimeError(f"patch anchor found {src.count(old)} times: {old[:60]!r}")
        if not fence:
            new = new.replace(_FENCE + "\n", "pass\n")
        src = src.replace(old, new)
    return src


def diagnose() -> dict:
    """Report (without enabling anything) the installed FlashInfer version, its kernel file's sha256, whether that
    sha is a verified one, and whether every patch anchor applies exactly once. Use it to bless a new version."""
    out = {"version": flashinfer_version(), "sha256": None, "known": False, "anchors_ok": False, "error": None}
    try:
        _, raw = _kernel_source()
        out["sha256"] = hashlib.sha256(raw).hexdigest()
        out["known"] = KNOWN_KERNEL_SHA256.get(out["version"]) == out["sha256"]
        _apply(raw.decode())
        out["anchors_ok"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return out


def patched_source(fence: bool = True) -> str:
    """The installed kernel module's source with PATCHES applied; raises unless (version, sha) is verified."""
    path, raw = _kernel_source()
    version = flashinfer_version()
    sha = hashlib.sha256(raw).hexdigest()
    want = KNOWN_KERNEL_SHA256.get(version)
    if want is None:
        raise RuntimeError(
            f"FlashInfer {version}: no verified b12x kernel sha (verified: {sorted(KNOWN_KERNEL_SHA256)})"
        )
    if sha != want:
        raise RuntimeError(f"{path}: sha256 {sha[:16]}.. is not FlashInfer {version}'s verified kernel")
    return _apply(raw.decode(), fence)


def _write(src: str) -> str:
    tag = hashlib.sha256(src.encode()).hexdigest()[:16]
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"b12x_mxfp8_fixed_{tag}.py")
    if not os.path.exists(path) or open(path).read() != src:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, path)  # atomic: ranks racing here write identical bytes
    return path


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fixed_runner(sm_major: int = 12, sm_minor: int = 0, enable_pdl: bool = True, out_dtype=None, fence: bool = True):
    """A B12xMxfp8GemmRunner (same interface, tactics and default plan as mm_mxfp8's) on the patched kernel, with its
    own kernel cache (attribute ``trtllm_race_fixed = True``); None when the patch cannot be applied (logged once).
    Build it eagerly (it JIT-compiles per tile on first forward): never first inside a CUDA-graph capture."""
    import torch

    out_dtype = out_dtype or torch.bfloat16
    key = (sm_major, sm_minor, enable_pdl, out_dtype, fence)
    if key in _STATE:
        return _STATE[key]
    runner = None
    try:
        mk = ("mods", fence)
        if mk not in _STATE:
            sfx = "" if fence else "_nofence"
            kmod = _load(f"{KMOD}_trtllm_fixed{sfx}", _write(patched_source(fence)))
            rmod_stock = importlib.import_module(RMOD)
            # a second copy of the runner module: its own kernel cache (the cache key holds no kernel class, so the
            # stock and fixed kernels must not share one)
            rmod = _load(f"flashinfer.gemm._trtllm_mm_mxfp8_fixed{sfx}", rmod_stock.__file__)
            _STATE[mk] = (kmod, rmod)
        kmod, rmod = _STATE[mk]
        saved = sys.modules[KMOD]
        sys.modules[KMOD] = kmod  # the runner factory imports the kernel class from here
        try:
            runner = rmod._b12x_gemm_mxfp8_runner(sm_major, sm_minor, enable_pdl, out_dtype)
        finally:
            sys.modules[KMOD] = saved
        runner.trtllm_race_fixed = True
    except Exception as e:  # noqa: BLE001
        _log(f"unavailable ({e!r}); callers keep their race-free fallback")
        runner = None
    _STATE[key] = runner
    return runner


def available() -> bool:
    return fixed_runner() is not None
