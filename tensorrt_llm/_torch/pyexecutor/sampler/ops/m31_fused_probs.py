# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused softmax + top-p renorm for the speculative verify's target probs on sm_103 (opt-in per process).

``compute_probs_from_logits_op`` without top-k runs a softmax (logits -> probs) and then a top-p renorm
(probs -> probs). A model that installs both sampler overrides (``flashinfer.set_softmax_override`` and
``flashinfer.set_top_p_renorm_override``) can arm this module with ``prebuild()``: when the installed softmax is
FlashInfer-exact (the override function carries ``m31_flashinfer_exact = True``) and the installed top-p renorm says
it takes the call (its ``m31_keep_all_takes(rows, top_p, device)`` attribute; such a renorm keeps every token on rows
with top_p >= 1), the two steps run as one launch (``m31_fused_probs_jit``) whose output is bit for bit those two
overrides in sequence.

``prebuild()`` builds the kernel and checks it bit for bit against the installed overrides on this rank's device
before arming it. Calls outside the kernel's contract return None, and the caller keeps the two-step path. Without
``prebuild()`` nothing here runs.
"""

from typing import Callable, Dict, Optional

import torch

from tensorrt_llm.logger import logger

from . import m31_fused_probs_jit as _jit

# Rows per call the one-launch kernel takes: 16 co-resident CTAs per row on 148-160 SMs.
MAX_ROWS = 9
MIN_VOCAB = 24576
MAX_VOCAB = 262144

_CHECK_VOCAB = 200064

_STATE: Dict[str, object] = {}
_WS: Dict[int, torch.Tensor] = {}
_SMS: Dict[int, int] = {}
_LOGGED = set()


def armed() -> bool:
    """Whether ``prebuild()`` armed the fused path in this process."""
    return bool(_STATE.get("ok"))


def _self_check_cases(device: torch.device):
    """Deterministic cases for the load-time check: the verify's shape and its sampling settings (temperature 1,
    top_p 0.95), top_p 1 (every token kept), other temperatures and top_p, ties, a flat and a one-hot row."""
    gen = torch.Generator(device=device)
    gen.manual_seed(130)
    d = _CHECK_VOCAB
    for rows, kind, temp, p in (
        (8, "lm", 1.0, 0.95),
        (8, "bf16", 1.0, 0.95),
        (8, "peaked", 1.0, 0.95),
        (8, "flat", 1.0, 0.95),
        (8, "lm", 1.0, 1.0),
        (8, "lm", 0.7, 0.8),
        (1, "lm", 1.0, 0.95),
        (8, "const", 1.0, 0.95),
    ):
        x = torch.randn(rows, d, device=device, generator=gen)
        if kind in ("lm", "bf16"):
            x = x * 3.0
            idx = torch.randint(0, d, (rows, 64), device=device, generator=gen)
            x.scatter_add_(1, idx, 4 + 14 * torch.rand(rows, 64, device=device, generator=gen) ** 3)
            if kind == "bf16":
                x = x.bfloat16().float()
        elif kind == "peaked":
            x = x * 6.0
        elif kind == "const":
            x = torch.zeros_like(x)
        yield (
            x.contiguous(),
            torch.full((rows,), temp, device=device),
            torch.full((rows,), p, device=device),
        )


def _sm_count(idx: int) -> int:
    sms = _SMS.get(idx)
    if sms is None:
        sms = _SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return sms


def prebuild(
    softmax: Optional[Callable] = None,
    top_p_renorm: Optional[Callable] = None,
) -> bool:
    """Build the one-launch kernel, check it bit for bit against ``top_p_renorm(softmax(logits, t), top_p)`` on this
    rank's device and arm the fused path when every case matches. ``softmax`` and ``top_p_renorm`` default to the
    sampler overrides installed in ``flashinfer``. Runs outside CUDA-graph capture (before warmup), once per process;
    returns whether the fused path is armed."""
    if "ok" in _STATE:
        return bool(_STATE["ok"])
    if torch.cuda.is_current_stream_capturing():
        return False
    from . import flashinfer as _fi

    softmax = softmax if softmax is not None else _fi.installed_softmax_override()
    top_p_renorm = (
        top_p_renorm if top_p_renorm is not None else _fi.installed_top_p_renorm_override()
    )
    idx = torch.cuda.current_device()
    device = torch.device("cuda", idx)
    ok = False
    if softmax is None or not getattr(softmax, "m31_flashinfer_exact", False):
        why = "the installed softmax override is not FlashInfer-exact"
    elif top_p_renorm is None or getattr(top_p_renorm, "m31_keep_all_takes", None) is None:
        why = "the installed top-p renorm override does not report the calls it takes"
    elif tuple(torch.cuda.get_device_capability(idx)) != (10, 3):
        why = "not sm_103"
    elif not _jit.load():
        why = "build failed"
    else:
        _WS[idx] = torch.zeros(MAX_ROWS * _jit.ws_bytes_per_row(), dtype=torch.uint8, device=device)
        bad = 0
        n = 0
        for lg, temps, top_p in _self_check_cases(device):
            probs = softmax(lg, temps)
            ref = top_p_renorm(probs, top_p) if probs is not None else None
            if ref is None:
                continue
            got = torch.full_like(lg, float("nan"))
            _jit.run(lg, temps, top_p, got, _WS[idx], True, False)
            n += 1
            bad += int(not torch.equal(ref, got))
        ok = n > 0 and bad == 0
        if n == 0:
            why = "the installed overrides declined every check case; two-step path kept"
        elif ok:
            why = f"load-time check passed ({n} cases bitwise); one launch, rows <= {MAX_ROWS}"
        else:
            why = f"load-time check failed on {bad} of {n} cases; two-step path kept"
    logger.info(f"Fused verify probs: {why}")
    _STATE["ok"] = ok
    return ok


def compute_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    pdl: bool,
) -> Optional[torch.Tensor]:
    """softmax(logits, temperatures) then the top-p renorm with every token kept on rows with top_p >= 1, in one
    launch; None when not armed or outside the kernel's contract."""
    if not _STATE.get("ok"):
        return None
    if (
        not isinstance(logits, torch.Tensor)
        or not logits.is_cuda
        or logits.dim() != 2
        or logits.dtype != torch.float32
        or not isinstance(top_p, torch.Tensor)
        or top_p.dim() != 1
        or top_p.device != logits.device
        or not isinstance(temperatures, torch.Tensor)
        or temperatures.dim() != 1
        or temperatures.device != logits.device
    ):
        return None
    rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    if (
        not 1 <= rows <= MAX_ROWS
        or not MIN_VOCAB <= vocab <= MAX_VOCAB
        or vocab % 4 != 0
        or top_p.shape[0] != rows
        or temperatures.shape[0] != rows
    ):
        return None
    idx = logits.device.index if logits.device.index is not None else torch.cuda.current_device()
    ws = _WS.get(idx)
    if ws is None or rows * _jit.CTAS_PER_ROW > _sm_count(idx) or not _jit.supports(rows, vocab):
        return None
    if not logits.is_contiguous() or logits.data_ptr() % 16 != 0:
        return None
    out = torch.empty_like(logits)
    if out.data_ptr() % 16 != 0:
        return None
    _jit.run(
        logits,
        temperatures.float().contiguous(),
        top_p.float().contiguous(),
        out,
        ws,
        True,
        pdl,
    )
    key = (rows, torch.cuda.is_current_stream_capturing())
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(f"Fused verify probs taken: rows={rows} vocab={vocab} capturing={int(key[1])}")
    return out
