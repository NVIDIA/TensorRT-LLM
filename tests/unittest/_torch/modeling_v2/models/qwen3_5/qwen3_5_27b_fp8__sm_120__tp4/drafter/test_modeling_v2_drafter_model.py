# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the DFlash drafter module on a small synthetic checkpoint.

Against an independent torch reference (per-request, fp32, concatenated context + block keys, explicit masks): the
target-hidden projection, the context K/V of every layer, and the block forward through three layers (two
sliding-window, one full). Then the four-rank split (ranks in threads, the all-reduce a barrier sum) against the
single-rank drafter, and the engine worker's checks of the drafter.
"""

import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter import (
    config as C,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter.model import (
    Qwen3DFlashDrafter,
)
from tensorrt_llm._utils import get_sm_version

from ._synthetic import HF_CONFIG, checkpoint

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")

BLOCK, CTX = 8, [100, 37, 5]
S = max(CTX) + BLOCK + 8


def _rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _rope(x, pos, theta=1e7):
    hd = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=x.device).float() / hd))
    ang = pos.float().view(-1, *([1] * (x.dim() - 2)), 1) * inv
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * ang.cos() - x2 * ang.sin(), x2 * ang.cos() + x1 * ang.sin()], dim=-1)


def _ref_ctx_kv(full, proj, pos, li):
    """Reference context K/V of layer li for projected hidden rows ``proj`` at positions ``pos``."""
    c, p = HF_CONFIG, f"layers.{li}.self_attn."
    k = (proj.float() @ full[p + "k_proj.weight"].float().T).view(
        -1, c["num_key_value_heads"], c["head_dim"]
    )
    v = (proj.float() @ full[p + "v_proj.weight"].float().T).view(
        -1, c["num_key_value_heads"], c["head_dim"]
    )
    return _rope(_rms(k, full[p + "k_norm.weight"].float()), pos), v


def _ref_forward(full, dims, noise, qpos, ctx_proj):
    """Block forward of one request: noise [blk, hidden]; ctx_proj [n, hidden]; positions: context 0..n-1."""
    c = HF_CONFIG
    hq, hkv, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    n, blk = ctx_proj.shape[0], noise.shape[0]
    x = noise.float()
    g = lambda k: full[k].float()  # noqa: E731
    for li in range(dims.layers):
        p = f"layers.{li}."
        h = _rms(x, g(p + "input_layernorm.weight"))
        q = _rope(
            _rms(
                (h @ g(p + "self_attn.q_proj.weight").T).view(blk, hq, d),
                g(p + "self_attn.q_norm.weight"),
            ),
            qpos,
        )
        kb = _rope(
            _rms(
                (h @ g(p + "self_attn.k_proj.weight").T).view(blk, hkv, d),
                g(p + "self_attn.k_norm.weight"),
            ),
            qpos,
        )
        vb = (h @ g(p + "self_attn.v_proj.weight").T).view(blk, hkv, d)
        kc, vc = _ref_ctx_kv(full, ctx_proj, torch.arange(n, device=noise.device), li)
        k = torch.cat([kc, kb]).repeat_interleave(hq // hkv, dim=1)
        v = torch.cat([vc, vb]).repeat_interleave(hq // hkv, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, k) * d**-0.5
        kpos = torch.arange(n + blk, device=noise.device).view(1, -1)
        qi = (n + torch.arange(blk, device=noise.device)).view(-1, 1)
        left, _ = dims.layer_windows[li]
        allowed = torch.ones(blk, n + blk, dtype=torch.bool, device=noise.device)
        if dims.layer_causal[li]:
            allowed &= kpos <= qi
        if left >= 0:
            allowed &= kpos >= qi - left
        a = torch.einsum(
            "hqk,khd->qhd", torch.softmax(scores.masked_fill(~allowed, float("-inf")), -1), v
        )
        x = x + a.reshape(blk, -1) @ g(p + "self_attn.o_proj.weight").T
        h = _rms(x, g(p + "post_attention_layernorm.weight"))
        gate, up = h @ g(p + "mlp.gate_proj.weight").T, h @ g(p + "mlp.up_proj.weight").T
        x = x + (F.silu(gate) * up) @ g(p + "mlp.down_proj.weight").T
    return _rms(x, g("norm.weight"))


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.fixture(scope="module")
def full():
    return checkpoint(seed=3, device="cuda")


@pytest.fixture(scope="module")
def inputs(full):
    g = torch.Generator(device="cuda").manual_seed(11)
    hid = HF_CONFIG["hidden_size"]
    caps = [torch.randn(n, 3 * hid, generator=g, device="cuda").to(torch.bfloat16) for n in CTX]
    noise = torch.randn(len(CTX), BLOCK, hid, generator=g, device="cuda").to(torch.bfloat16)
    return caps, noise


def _drafter(full, tp=1, rank=0, allreduce=None):
    dims = C.DrafterDims.from_config(HF_CONFIG, tp)
    m = Qwen3DFlashDrafter(dims, rank=rank, allreduce=allreduce)
    m.load_weights(full)
    return m


def _fill_cache(m, caps, slots):
    L, hkv, hd = m._num_attn_layers, m._num_kv_heads, m._head_dim
    kc = torch.zeros(len(CTX) + 1, L, S, hkv, hd, dtype=torch.bfloat16, device="cuda")
    vc = torch.zeros_like(kc)
    for cap, slot in zip(caps, slots):
        k, v = m.precompute_context_kv(
            m.project_target_hidden(cap), torch.arange(cap.shape[0], device="cuda")
        )
        kc[slot, :, : cap.shape[0]] = k.transpose(0, 1)
        vc[slot, :, : cap.shape[0]] = v.transpose(0, 1)
    return kc, vc


def _block(m, noise, kc, vc, slots):
    n = torch.tensor(CTX, dtype=torch.int32, device="cuda")
    qpos = n.view(-1, 1) + torch.arange(BLOCK, device="cuda", dtype=torch.int32)
    return m.dflash_forward(
        noise, qpos, n, kc, vc, torch.tensor(slots, dtype=torch.int32, device="cuda")
    )


def test_projection_and_context_kv_match_reference(full, inputs):
    caps, _ = inputs
    m = _drafter(full)
    proj = m.project_target_hidden(caps[0])
    ref = _rms(caps[0].float() @ full["fc.weight"].float().T, full["hidden_norm.weight"].float())
    assert _rel(proj, ref) < 1e-2
    pos = torch.arange(caps[0].shape[0], device="cuda")
    k, v = m.precompute_context_kv(proj, pos)
    assert k.shape == (CTX[0], 3, 4, 64) and v.shape == k.shape
    for li in range(3):
        rk, rv = _ref_ctx_kv(full, proj, pos, li)
        assert _rel(k[:, li], rk) < 1e-2 and _rel(v[:, li], rv) < 1e-2


def test_block_forward_matches_reference(full, inputs):
    caps, noise = inputs
    m = _drafter(full)
    slots = [2, 0, 1]
    kc, vc = _fill_cache(m, caps, slots)
    ctx_k = [kc[slot, :, :n].clone() for slot, n in zip(slots, CTX)]
    ctx_v = [vc[slot, :, :n].clone() for slot, n in zip(slots, CTX)]
    out = _block(m, noise, kc, vc, slots)
    # The context K and V of every request and layer are exactly as the context pass left them.
    for slot, n, k0, v0 in zip(slots, CTX, ctx_k, ctx_v):
        assert torch.equal(kc[slot, :, :n], k0) and torch.equal(vc[slot, :, :n], v0), slot
    assert out.shape == (len(CTX) * BLOCK, HF_CONFIG["hidden_size"]) and out.dtype == torch.bfloat16
    dims = m.dims
    for b, cap in enumerate(caps):
        ref = _ref_forward(
            full,
            dims,
            noise[b],
            torch.arange(CTX[b], CTX[b] + BLOCK, device="cuda"),
            m.project_target_hidden(cap),
        )
        assert _rel(out[b * BLOCK : (b + 1) * BLOCK], ref) < 3e-2, f"request {b}"
    # The block's own K/V were appended after the context, the context left alone.
    assert (
        kc[0, 0, CTX[1] : CTX[1] + BLOCK].abs().sum() > 0
        and kc[0, 0, CTX[1] + BLOCK :].abs().sum() == 0
    )


def test_forward_is_deterministic_and_slot_independent(full, inputs):
    caps, noise = inputs
    m = _drafter(full)
    kc, vc = _fill_cache(m, caps, [2, 0, 1])
    a = _block(m, noise, kc.clone(), vc.clone(), [2, 0, 1])
    kc2, vc2 = _fill_cache(m, caps, [0, 1, 2])
    b = _block(m, noise, kc2, vc2, [0, 1, 2])
    assert torch.equal(a, b) and torch.equal(a, _block(m, noise, kc.clone(), vc.clone(), [2, 0, 1]))


class _BarrierSum:
    def __init__(self, n):
        self.n, self.slots, self.barrier = n, [None] * n, threading.Barrier(n, timeout=120)

    def rank(self, r):
        def reduce(x):
            self.slots[r] = x
            self.barrier.wait()
            out = self.slots[0].clone()
            for y in self.slots[1:]:
                out += y
            self.barrier.wait()
            return out

        return reduce


def test_tp4_matches_tp1(full, inputs):
    caps, noise = inputs
    slots = [2, 0, 1]
    ref_m = _drafter(full)
    kc, vc = _fill_cache(ref_m, caps, slots)
    ref = _block(ref_m, noise, kc, vc, slots)

    sync, outs, errors = _BarrierSum(4), [None] * 4, []

    def run(r):
        try:
            torch.cuda.set_device(0)
            m = _drafter(full, tp=4, rank=r, allreduce=sync.rank(r))
            kcr, vcr = _fill_cache(m, caps, slots)
            outs[r] = _block(m, noise, kcr, vcr, slots)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001 — reported below with the rank
            errors.append((r, repr(e)))
            sync.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(4)]
    [t.start() for t in threads]
    [t.join(180) for t in threads]
    assert not errors, errors
    for o in outs[1:]:
        assert torch.equal(o, outs[0]), "ranks disagree"
    assert _rel(outs[0], ref) < 2e-2


def _spec_config(**kw):
    from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig

    return DFlashDecodingConfig(max_draft_len=7, speculative_model="unused", **kw)


def test_worker_binds_the_drafter(full):
    from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter.worker import (
        Qwen3DFlashWorker,
    )
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=1, rank=0, tp_size=1)
    m = _drafter(full)
    worker = Qwen3DFlashWorker(_spec_config(), mapping)
    worker.set_draft_model(m)
    assert worker._dflash_attention_backend == "VANILLA"
    # What the worker reads when it sizes its context arena and embeds the block.
    assert (m._num_attn_layers, m._num_heads, m._num_kv_heads, m._head_dim, m._kv_factor) == (
        3,
        8,
        4,
        64,
        2,
    )
    assert m.draft_model_full.model.d2t is None and m.mask_token_id == 7 and m.block_size == 16
    m.set_embed_tokens(
        lambda ids: torch.zeros(ids.shape[0], 256, device=ids.device, dtype=torch.bfloat16)
    )
    assert m.draft_model_full.model.embed_tokens is not None
    assert worker.block_width_for(worker.spec_config) == 8


def test_worker_refuses_what_the_drafter_cannot_serve(full):
    from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter.worker import (
        Qwen3DFlashWorker,
    )
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=1, rank=0, tp_size=1)
    with pytest.raises(ValueError, match="VANILLA"):
        Qwen3DFlashWorker(_spec_config(attention_backend="TRTLLM"), mapping)
    with pytest.raises(ValueError, match="block_size"):
        too_long = _spec_config()
        too_long.max_draft_len = 16
        Qwen3DFlashWorker(too_long, mapping).set_draft_model(_drafter(full))
    with pytest.raises(TypeError):
        Qwen3DFlashWorker(_spec_config(), mapping).set_draft_model(SimpleNamespace())
