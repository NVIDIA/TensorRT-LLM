# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA speculative verify of B requests, 1 + num_spec new tokens each: replay of the previous round's accepted
drafts, then the conv, the gated delta rule and the gated output RMS norm of the new tokens, with the state and
conv window committed after the first (golden) token and the new drafts cached for the next round."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_kda_mtp_ops  # noqa: F401 -- registers trtllm::kda_mtp_decode
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.ssm.kda_mtp_verify import kda_mtp_verify

#: KDA's K = V, and the committed conv window (conv width 4 - 1).
_HEAD_DIM = 128
_WINDOW = 3
#: The q / k L2-norm epsilon the kernel adds to the sum of squares.
_QK_NORM_EPS = 1e-6
#: The alignment the op promises its CuTe kernels for every tensor operand but the metadata and beta cache.
_ALIGN = 16


class KdaMtpDecode(OpWrapper):
    """Verify ``1 + num_spec`` packed new tokens per request in one launch; return the normalized output.

    Request ``n`` owns state slot ``s = ssm_state_indices[n]``, replay slot ``r = replay_state_indices[n]`` (``s``
    when not given) and rows ``n * (1 + num_spec) + j`` of the token inputs. State row ``s`` holds the state after
    its last golden token; replay row ``r`` holds the raw conv inputs ``cs_*[r, :, 0:3]`` before it and, from the
    previous round, ``num_spec`` drafts: their raw inputs ``cs_*[r, :, 3:3 + num_spec]`` and their normalized k,
    log-decay g, v and beta in ``k_cache`` / ``g_cache`` / ``v_cache`` / ``beta_cache``. Of those, the first
    ``a = num_accepted_tokens[r]`` were accepted.

    The kernel replays the a accepted drafts on the state (``S <- S * exp(g)``, ``S <- S + beta (v - S k) k^T``
    from the caches), then runs the new tokens: q, k, v are ``silu(sum_j w[:, j] * x[t + j])`` over the raw
    sequence ``[window | accepted drafts | new tokens]``, q and k L2-normalized with ``rsqrt(sum(x^2) + 1e-6)``
    (q then scaled), ``beta = sigmoid(beta_logit)``, ``g = lower_bound * sigmoid(exp(A_log[h]) * (g_raw +
    dt_bias))``, then the same recurrence and ``o = S q``. The output is
    ``o * rsqrt(mean(o^2) + onorm_eps) * onorm_weight * sigmoid(onorm_g)``.

    In place, at state slot s: the state after the golden token (rounded to the pool dtype); at replay slot r:
    the conv window of the three raw inputs ending at the golden token, and for draft ``j >= 1`` its raw inputs in
    conv column ``2 + j`` and its k, g, v and beta in cache row ``j - 1``. ``num_accepted_tokens`` is read, not
    written: the runtime records the next round's count after sampling.

    The op's mode is fixed to the runtime's verify: packed token rows (no ``cu_seqlens``), slot-indexed accepted
    counts, the gated RMS norm fused, no metadata hints.

    Args:
        x_q, x_k, x_v: bf16 ``[1, B * (1 + num_spec), H, 128]`` new conv inputs; head and channel axes dense, the
            row stride free (column sections of the fused projection).
        w_q, w_k, w_v: contiguous fp32 ``[H * 128, 4]`` conv taps.
        cs_q, cs_k, cs_v: bf16 ``[replay_slots, H * 128, >= 3 + num_spec]`` replay conv caches, dim-contiguous
            (stride 1 along channels), updated in place.
        g: bf16 ``[1, T, H, 128]`` raw forget-gate logits; beta: bf16 ``[1, T, H]`` beta logits, unit head stride.
        A_log: fp32 ``[H]``; dt_bias: fp32 ``[H * 128]``.
        recurrent_state: fp32 or bf16 ``[slots, H, 128, 128]`` V-first pool, updated in place.
        k_cache, v_cache: bf16 (or fp32) ``[replay_slots, num_spec, H * 128]``; g_cache: fp32
            ``[replay_slots, num_spec, H * 128]``; beta_cache: bf16 (or fp32) ``[replay_slots, num_spec, H]``; all
            updated in place.
        ssm_state_indices: int32 ``[B]`` unique state slots.
        num_accepted_tokens: int32 ``[>= replay_slots]``, replay-slot-indexed (``prev_num_accepted_tokens``), each
            used entry in ``[0, num_spec]``.
        num_spec: drafts per round (at most 7).
        lower_bound: the gate bound; scale: the q scale (``128 ** -0.5``).
        onorm_g: bf16 ``[1, T, H, 128]`` output-gate logits; onorm_weight: fp32 ``[128]``; onorm_eps: its epsilon.
        replay_state_indices: int32 ``[B]`` unique replay slots, when the replay caches (conv caches, k / g / v /
            beta caches and the accepted counts) are a pool of their own; ``None`` when they share the state slots,
            which the replay pools must then cover.
        out: optional contiguous bf16 ``[1, B * (1 + num_spec), H, 128]`` the output is written to.

    Returns:
        The bf16 ``[1, B * (1 + num_spec), H, 128]`` output: ``out`` when given, a new contiguous tensor otherwise.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    # GLM-5.3-Flash's KDA at TP4 (16 of 64 heads). The op's own edges here; the MTP-3 and MTP-4 steps the
    # target runs are in this entry's test. An fp32 state with up to three drafts (the layer's dtypes, 16-byte
    # aligned rows) runs the target's tensor-core kernel (``kernels/ssm/kda_mtp_verify.py``) at every batch size;
    # other calls run the shared verify (with 16 heads: the cluster-pair kernel while B * H <= 64, one CTA per
    # (head, request) while B * H fits the SMs, the two-CTA-per-SM kernel beyond).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one draft per round, every request accepting it: the shortest replay",
            spec=dict(batch=3, num_spec=1, pending=(1, 1, 1), state_dtype=torch.float32, pool=8),
        ),
        Cell(
            why="seven drafts, accepted counts 0..7: the shared kernels' longest chunk (2 * 7 + 1 tokens)",
            spec=dict(
                batch=8,
                num_spec=7,
                pending=(0, 1, 2, 3, 4, 5, 6, 7),
                state_dtype=torch.bfloat16,
                pool=12,
            ),
        ),
        Cell(
            why="replay caches in a pool of their own, smaller than the state pool: replay and state slots differ",
            spec=dict(
                batch=6,
                num_spec=3,
                pending=(3, 0, 2, 1, 3, 2),
                state_dtype=torch.float32,
                pool=12,
                replay_pool=8,
            ),
        ),
    )
    note = """
    Fused: conv, SiLU, q/k norm, gate and beta activation, replay, recurrence and
    the gated RMS norm (on the bf16-rounded raw output, as the kernels' epilogues
    do); projections are the caller's. Both the target's kernel and the shared
    kernels it falls back to run the recurrence on tensor cores in 3xTF32 (the
    target's within about 5e-7 of fp32, the shared ones' within about 5e-5); both
    compute q, k, the gates, beta and v with the same instructions, so the replay
    caches and conv windows they write are bitwise equal, and the committed state
    and the outputs differ by the rounding of the recurrence. Gates, exponents and
    the norm are fp32 with fast exp / rcp / rsqrt. The committed state is rounded
    to nearest for a bf16 pool. Conv caches hold raw bf16 inputs and are bit copies.

    State protocol: after the call each used slot holds the state as of its golden
    token, with the new drafts pending in the caches. The runtime records how many
    were accepted in num_accepted_tokens before the next verify; nothing promotes
    states on the host. The caches must be seeded from the live conv pool after a
    prefill or a plain decode advanced it, and pending drafts committed before a
    slot is released or moved.

    Each slot appears once per call. The kernel clamps a count above num_spec to
    num_spec and does not guard a negative one (is_valid refuses both).
    Every tensor operand is taken as 16-byte aligned except the int32 metadata
    and the beta cache (whose alignment the op derives); the op does not check it.
    Operands reach the kernels through DLPack, which refuses tensors that require
    grad: pass parameters detached. The first call per layout compiles (CuTe
    DSL); warm it outside CUDA-graph capture. The batch size is a runtime extent.
    """

    def __call__(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        cs_q: torch.Tensor,
        cs_k: torch.Tensor,
        cs_v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        v_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_spec: int,
        lower_bound: float,
        scale: float,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        onorm_eps: float,
        replay_state_indices: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        result = kda_mtp_verify(
            x_q=x_q,
            x_k=x_k,
            x_v=x_v,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            k_cache=k_cache,
            g_cache=g_cache,
            v_cache=v_cache,
            beta_cache=beta_cache,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            num_spec=num_spec,
            lower_bound=lower_bound,
            scale=scale,
            onorm_g=onorm_g,
            onorm_weight=onorm_weight,
            onorm_eps=onorm_eps,
            replay_state_indices=replay_state_indices,
            out=out,
        )
        if result is not None:
            return result
        result = torch.ops.trtllm.kda_mtp_decode(
            x_q=x_q,
            x_k=x_k,
            x_v=x_v,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            k_cache=k_cache,
            g_cache=g_cache,
            v_cache=v_cache,
            beta_cache=beta_cache,
            ssm_state_indices=ssm_state_indices,
            cu_seqlens=None,
            num_spec=num_spec,
            num_accepted_tokens=num_accepted_tokens,
            lower_bound=lower_bound,
            scale=scale,
            zero_accepted_hint=False,
            regular_metadata_hint=False,
            packed_token_layout=True,
            onorm_g=onorm_g,
            onorm_weight=onorm_weight,
            onorm_eps=onorm_eps,
            fuse_output_norm=True,
            replay_state_indices=replay_state_indices,
        )
        return result if out is None else out.copy_(result)

    def reference(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        cs_q: torch.Tensor,
        cs_k: torch.Tensor,
        cs_v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        v_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_spec: int,
        lower_bound: float,
        scale: float,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        onorm_eps: float,
        replay_state_indices: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """``(out, recurrent_state, cs_q, cs_k, cs_v, k_cache, g_cache, v_cache, beta_cache)`` as the call leaves
        them; mutates nothing (``out`` is ignored).

        Token by token in fp32 (elementwise products and sums, no matmul). Every store rounds once to its buffer's
        dtype; ``out`` is normalized from the fp32 raw output (the kernel rounds that to bf16 first, a
        difference of at most 2^-9 relative that the test's band covers).
        """
        heads = A_log.shape[0]
        steps = 1 + num_spec
        rate = A_log.float().exp().reshape(heads, 1)
        bias = dt_bias.float().reshape(heads, _HEAD_DIM)
        weights = [w.float() for w in (w_q, w_k, w_v)]  # [H * 128, 4]
        tokens = [x[0].float().reshape(x.shape[1], -1) for x in (x_q, x_k, x_v)]  # [T, H * 128]
        out = torch.zeros(x_v.shape[1:], dtype=torch.float32, device=x_v.device)  # [T, H, V]
        state_after = recurrent_state.clone()
        convs_after = [cs.clone() for cs in (cs_q, cs_k, cs_v)]
        caches_after = [cache.clone() for cache in (k_cache, g_cache, v_cache, beta_cache)]
        counts = num_accepted_tokens.tolist()
        state_slots = ssm_state_indices.tolist()
        replay_slots = (
            state_slots if replay_state_indices is None else replay_state_indices.tolist()
        )

        def step(
            state: torch.Tensor,
            key: torch.Tensor,
            log_decay: torch.Tensor,
            value: torch.Tensor,
            b: torch.Tensor,
        ) -> torch.Tensor:
            state = state * log_decay.exp().unsqueeze(-2)
            err = (value - (state * key.unsqueeze(-2)).sum(-1)) * b.unsqueeze(-1)
            return state + err.unsqueeze(-1) * key.unsqueeze(-2)

        for n, (slot, replay) in enumerate(zip(state_slots, replay_slots)):
            accepted = min(counts[replay], num_spec)
            state = recurrent_state[slot].float()  # [H, V, K]
            for t in range(accepted):
                state = step(
                    state,
                    k_cache[replay, t].float().reshape(heads, _HEAD_DIM),
                    g_cache[replay, t].float().reshape(heads, _HEAD_DIM),
                    v_cache[replay, t].float().reshape(heads, _HEAD_DIM),
                    beta_cache[replay, t].float(),
                )
            # The raw conv inputs in order: the committed window, the accepted drafts, the new tokens.
            rows = slice(n * steps, (n + 1) * steps)
            raw = [
                torch.cat([cs[replay, :, : _WINDOW + accepted].float().t(), x[rows]], dim=0)
                for cs, x in zip((cs_q, cs_k, cs_v), tokens)
            ]
            for j in range(steps):
                t = accepted + j
                conv = [
                    torch.nn.functional.silu(
                        sum(seq[t + tap] * w[:, tap] for tap in range(_WINDOW + 1))
                    ).reshape(heads, _HEAD_DIM)
                    for seq, w in zip(raw, weights)
                ]
                q, key, value = conv
                q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + _QK_NORM_EPS) * scale
                key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + _QK_NORM_EPS)
                row = n * steps + j
                log_decay = lower_bound * torch.sigmoid(rate * (g[0, row].float() + bias))
                b = beta[0, row].float().sigmoid()
                state = step(state, key, log_decay, value, b)
                o = (state * q.unsqueeze(-2)).sum(-1)  # [H, V]
                o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + onorm_eps)
                out[row] = o * onorm_weight.float() * onorm_g[0, row].float().sigmoid()
                if j == 0:
                    state_after[slot] = state.to(state_after.dtype)
                    for cs_after, seq in zip(convs_after, raw):
                        cs_after[replay, :, :_WINDOW] = (
                            seq[t + 1 : t + 1 + _WINDOW].t().to(cs_after.dtype)
                        )
                else:
                    for cs_after, seq in zip(convs_after, raw):
                        cs_after[replay, :, _WINDOW + j - 1] = seq[t + _WINDOW].to(cs_after.dtype)
                    for cache, value_row in zip(caches_after, (key, log_decay, value, b)):
                        cache[replay, j - 1] = value_row.reshape(cache.shape[2:]).to(cache.dtype)
        return (out.unsqueeze(0).to(x_v.dtype), state_after, *convs_after, *caches_after)

    def is_valid(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        cs_q: torch.Tensor,
        cs_k: torch.Tensor,
        cs_v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        v_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_spec: int,
        lower_bound: float,
        scale: float,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        onorm_eps: float,
        replay_state_indices: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> None:
        # The op checks shapes, dtypes, unit strides and the vectorized layouts itself; it never reads the
        # metadata on the host and takes the operand alignment on trust.
        slots = ssm_state_indices.tolist()
        assert len(set(slots)) == len(slots), (
            "ssm_state_indices must name each slot once: two requests on a slot race on its state and caches"
        )
        assert all(0 <= slot < recurrent_state.shape[0] for slot in slots), (
            "ssm_state_indices must lie in the pool: the kernel indexes every pool with them unchecked"
        )
        replay_slots = slots if replay_state_indices is None else replay_state_indices.tolist()
        assert len(replay_slots) == len(slots) and len(set(replay_slots)) == len(replay_slots), (
            "replay_state_indices must name one replay slot per request, each once: two requests on a replay "
            "slot race on its caches"
        )
        replay_pool = min(
            t.shape[0] for t in (cs_q, cs_k, cs_v, k_cache, g_cache, v_cache, beta_cache)
        )
        assert all(0 <= slot < replay_pool for slot in replay_slots), (
            "the replay slots must lie in the replay pools: the kernel indexes them unchecked"
        )
        # A count tensor shorter than the pool is the op's own (loud) refusal; only the values are checked here.
        counts = num_accepted_tokens.tolist()
        assert all(0 <= counts[slot] <= num_spec for slot in replay_slots if slot < len(counts)), (
            f"num_accepted_tokens of a used slot must be in [0, {num_spec}]: a larger count is clamped and "
            "a negative one shifts the request onto other requests' token rows"
        )
        operands = dict(
            x_q=x_q,
            x_k=x_k,
            x_v=x_v,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            k_cache=k_cache,
            g_cache=g_cache,
            v_cache=v_cache,
            onorm_g=onorm_g,
            onorm_weight=onorm_weight,
        )
        misaligned = [name for name, t in operands.items() if t.data_ptr() % _ALIGN]
        assert not misaligned, (
            f"{misaligned} must start 16-byte aligned: the kernels assume it unchecked"
        )


kda_mtp_decode = KdaMtpDecode()


class KdaMtpDecodeGated(OpWrapper):
    """``kda_mtp_decode`` with the gates' up projections in the same launch: the forget-gate and output-gate logits
    are ``g = gate_in[:, :128] @ f_b^T`` and ``onorm_g = gate_in[:, 128:256] @ g_b^T`` (bf16 products, fp32
    accumulation rounded once to bf16), then the verify of ``kda_mtp_decode`` on them.

    Args:
        x_q .. A_log, dt_bias, recurrent_state .. scale, onorm_weight, onorm_eps, replay_state_indices, out: as
            ``kda_mtp_decode``.
        gate_in: bf16 ``[T, >= 256]``, the new tokens' ``[f_a | g_a]`` rows (columns 0 .. 255), unit column
            stride (a column section of the fused input projection).
        beta: bf16 ``[1, T, H]`` beta logits, unit head stride.
        f_b, g_b: bf16 ``[H * 128, 128]``, this rank's rows of the gates' up projections.

    Returns:
        The bf16 ``[1, T, H, 128]`` output, as ``kda_mtp_decode``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    # The calls the GLM target makes (MTP-3, an fp32 state) run the target's tensor-core verify with the gate
    # projections fused; any other call computes the gates with a batched GEMM and runs ``kda_mtp_decode``.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="MTP-3 verify of one request, all three drafts pending: the fused kernel's smallest grid",
            spec=dict(batch=1, num_spec=3, pending=(3,), state_dtype=torch.float32, pool=4),
        ),
        Cell(
            why="MTP-3 verify of eight requests, 0..3 drafts pending, replay caches in a pool of their own",
            spec=dict(
                batch=8,
                num_spec=3,
                pending=(3, 0, 2, 1, 1, 3, 0, 2),
                state_dtype=torch.float32,
                pool=12,
                replay_pool=10,
            ),
        ),
        Cell(
            why="MTP-4 verify: outside the fused kernel, the batched GEMM and kda_mtp_decode",
            spec=dict(batch=3, num_spec=4, pending=(0, 2, 4), state_dtype=torch.float32, pool=8),
        ),
    )
    note = """
    The gate logits are the bf16 rounding of fp32 tensor-core sums over k-steps 0 .. 7
    in order (m16n8k16 MMAs), the arithmetic of the batched GEMM layers/kda.py runs
    otherwise: on GB300 the two give the same bits (cuBLAS's bmm against tensor-core
    sums of 16..128-wide K blocks, 4..128 rows, every element), so the call returns
    what bmm + kda_mtp_decode return. The fused kernel is a programmatic dependent
    launch: it reads the state, the replay caches, the conv windows and the weights
    before its grid-dependency wait, so none of them may be written by the kernel
    before it in the stream; the token rows, beta and gate_in are read after it.
    One CTA per (head, request) with 181 KB of shared memory: one CTA per SM.
    """

    def __call__(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        cs_q: torch.Tensor,
        cs_k: torch.Tensor,
        cs_v: torch.Tensor,
        gate_in: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        v_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_spec: int,
        lower_bound: float,
        scale: float,
        f_b: torch.Tensor,
        g_b: torch.Tensor,
        onorm_weight: torch.Tensor,
        onorm_eps: float,
        replay_state_indices: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kwargs = dict(
            x_q=x_q,
            x_k=x_k,
            x_v=x_v,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            k_cache=k_cache,
            g_cache=g_cache,
            v_cache=v_cache,
            beta_cache=beta_cache,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            num_spec=num_spec,
            lower_bound=lower_bound,
            scale=scale,
            onorm_weight=onorm_weight,
            onorm_eps=onorm_eps,
            replay_state_indices=replay_state_indices,
            out=out,
        )
        result = kda_mtp_verify(g=None, onorm_g=None, gate_in=gate_in, f_b=f_b, g_b=g_b, **kwargs)
        if result is not None:
            return result
        g, onorm_g = _gate_logits(gate_in, f_b, g_b)
        return kda_mtp_decode(g=_per_head(g), onorm_g=_per_head(onorm_g), **kwargs)

    def reference(self, *args: torch.Tensor, **kwargs) -> tuple[torch.Tensor, ...]:
        """``kda_mtp_decode.reference`` on the gate logits of fp32 products rounded once to bf16; mutates
        nothing."""
        call = _bind_gated(*args, **kwargs)
        gate_in, f_b, g_b = call.pop("gate_in"), call.pop("f_b"), call.pop("g_b")
        with true_fp32_matmul():
            g = (gate_in[:, :_HEAD_DIM].float() @ f_b.float().t()).to(torch.bfloat16)
            onorm_g = (gate_in[:, _HEAD_DIM : 2 * _HEAD_DIM].float() @ g_b.float().t()).to(
                torch.bfloat16
            )
        return kda_mtp_decode.reference(g=_per_head(g), onorm_g=_per_head(onorm_g), **call)

    def is_valid(self, *args: torch.Tensor, **kwargs) -> None:
        call = _bind_gated(*args, **kwargs)
        gate_in, f_b, g_b = call.pop("gate_in"), call.pop("f_b"), call.pop("g_b")
        tokens, heads = call["x_q"].shape[1], call["A_log"].shape[0]
        assert (
            gate_in.dim() == 2 and gate_in.shape[0] == tokens and gate_in.shape[1] >= 2 * _HEAD_DIM
        ), f"gate_in must be [T, >= {2 * _HEAD_DIM}] with T = {tokens}, not {tuple(gate_in.shape)}"
        assert (
            gate_in.stride(1) == 1
            and gate_in.data_ptr() % _ALIGN == 0
            and (gate_in.stride(0) * gate_in.element_size()) % _ALIGN == 0
        ), (
            "gate_in's rows must be unit-stride and 16-byte aligned: the kernel copies 16-byte chunks"
        )
        for name, t in (("f_b", f_b), ("g_b", g_b)):
            assert t.shape == (heads * _HEAD_DIM, _HEAD_DIM) and t.dtype == torch.bfloat16, (
                f"{name} must be bf16 [{heads * _HEAD_DIM}, {_HEAD_DIM}], not {t.dtype} {tuple(t.shape)}"
            )
        kda_mtp_decode.is_valid(g=gate_in, onorm_g=gate_in, **call)


_GATED_ARGS = (
    "x_q",
    "x_k",
    "x_v",
    "w_q",
    "w_k",
    "w_v",
    "cs_q",
    "cs_k",
    "cs_v",
    "gate_in",
    "beta",
    "A_log",
    "dt_bias",
    "recurrent_state",
    "k_cache",
    "g_cache",
    "v_cache",
    "beta_cache",
    "ssm_state_indices",
    "num_accepted_tokens",
    "num_spec",
    "lower_bound",
    "scale",
    "f_b",
    "g_b",
    "onorm_weight",
    "onorm_eps",
    "replay_state_indices",
    "out",
)


def _bind_gated(*args, **kwargs) -> dict:
    """``KdaMtpDecodeGated``'s arguments by name."""
    call = dict(zip(_GATED_ARGS, args))
    call.update(kwargs)
    call.setdefault("replay_state_indices", None)
    call.setdefault("out", None)
    return call


def _gate_logits(gate_in: torch.Tensor, f_b: torch.Tensor, g_b: torch.Tensor):
    """``(gate_in[:, :128] @ f_b^T, gate_in[:, 128:256] @ g_b^T)`` as one batched GEMM, bf16 ``[T, H * 128]``
    each (the layer's unfused form)."""
    pair = gate_in[:, : 2 * _HEAD_DIM].reshape(-1, 2, _HEAD_DIM).transpose(0, 1)
    weights = torch.stack((f_b, g_b)).transpose(1, 2)
    gates = torch.bmm(pair, weights)
    return gates[0], gates[1]


def _per_head(cols: torch.Tensor) -> torch.Tensor:
    return cols.unflatten(-1, (-1, _HEAD_DIM)).unsqueeze(0)


kda_mtp_decode_gated = KdaMtpDecodeGated()
