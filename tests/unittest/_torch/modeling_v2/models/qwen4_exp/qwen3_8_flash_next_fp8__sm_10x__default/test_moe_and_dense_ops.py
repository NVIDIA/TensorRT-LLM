# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for how the FP8 target runs its MoE: the expert windows and padding rows, the
decode front end (`fp8_block_scale_moe_front`), and the block-major decode experts' fold and
block deal."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (  # noqa: E501
    moe_tpb_decode__decode as _tpb,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.fp8_block_scale_moe_runner__cached_dispatch import (  # noqa: E501
    BLOCK,
    fp8_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.moe_front_router_quant__decode import (  # noqa: E501
    moe_front_router_quant,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.renorm_moe_routing_op import (  # noqa: E501
    renorm_moe_routing_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.quantization.fp8_quantize_1x128 import (  # noqa: E501
    fp8_quantize_1x128,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default.ops.moe.fp8_block_scale_moe_front import (  # noqa: E501
    fp8_block_scale_moe_front,
)

__extra_import_path__ = ["../../.."]
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
)

assert torch.cuda.is_available(), "the MoE and dense entries require a CUDA device"

DEV = "cuda"


# ------------------------------------------------------- fp8_block_scale_moe_runner ---


def _moe_compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Gate in bf16 ulp of each row's max: 16 element-wise, 0.75 RMS. Kernel and reference differ
    only by accumulation order and FC1 sums at e4m3 rounding boundaries (measured 6.65 / 0.306)."""
    assert out.dtype == ref.dtype == torch.bfloat16, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    o, r = out.float(), ref.float()
    rowmax = r.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    d = (o - r) / (rowmax * 2.0**-8)
    elt, rms = d.abs().max().item(), d.pow(2).mean().sqrt().item()
    assert elt <= 16.0, f"{elt:.2f} ulp element-wise > 16"
    assert rms <= 0.75, f"{rms:.3f} ulp RMS > 0.75"


CKPT = dict(hidden=2560, inter=640, num_experts=512, top_k=10)

_WEIGHTS: dict = {}


def _weights(hidden: int, inter: int, experts: int, seed: int):
    """`(w1, w1s, w2, w2s)` drawn directly in e4m3 / fp32, so every value is exact. Cached: the
    checkpoint stack is 2.5 GB. Drawn 32 experts at a time to cap the fp32 transient."""
    key = (hidden, inter, experts, seed)
    if key not in _WEIGHTS:
        g = torch.Generator(device=DEV).manual_seed(seed)
        w1 = torch.empty(experts, 2 * inter, hidden, dtype=torch.float8_e4m3fn, device=DEV)
        w2 = torch.empty(experts, hidden, inter, dtype=torch.float8_e4m3fn, device=DEV)
        for lo in range(0, experts, 32):
            hi = min(lo + 32, experts)
            w1[lo:hi] = torch.randn(hi - lo, 2 * inter, hidden, device=DEV, generator=g)
            w2[lo:hi] = torch.randn(hi - lo, hidden, inter, device=DEV, generator=g)
        w1s = 0.01 + 0.02 * torch.rand(
            experts, 2 * inter // BLOCK, hidden // BLOCK, device=DEV, generator=g
        )
        w2s = 0.01 + 0.02 * torch.rand(
            experts, hidden // BLOCK, inter // BLOCK, device=DEV, generator=g
        )
        _WEIGHTS[key] = (w1, w1s, w2, w2s)
    return _WEIGHTS[key]


def _stack_window(
    offset: int, width: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(w1, w1s, w2, w2s)` of experts `[offset, offset + width)` of the checkpoint-shape stack."""
    win = slice(offset, offset + width)
    w1, w1s, w2, w2s = (t[win] for t in _weights(2560, 640, 512, seed=2560 + 640 + 512))
    return w1, w1s, w2, w2s


def _kwargs(hs, hs_scale, weights, offset, local, num_experts=512, top_k=10, inter=640, **routing):
    w1, w1s, w2, w2s = weights
    # fmt: off
    base = dict(
        routing_logits=None, routing_bias=None, hidden_states=hs, hidden_states_scale=hs_scale,
        gemm1_weights=w1, gemm1_weights_scale=w1s, gemm2_weights=w2, gemm2_weights_scale=w2s,
        num_experts=num_experts, top_k=top_k, num_fused_shared_experts=None, n_group=None,
        topk_group=None, intermediate_size=inter, local_expert_offset=offset,
        local_num_experts=local, routed_scaling_factor=None, routing_method_type=1,
        topk_weights=None, topk_ids=None, gemm1_clamp_limit=None,
    )
    # fmt: on
    return dict(base, **routing)


def _runner_kwargs(xq, xsf, offset, width, **routing) -> dict:
    return _kwargs(xq, xsf, _stack_window(offset, width), offset, width, **routing)


def _args(
    tokens, hidden, inter, num_experts, top_k, local_expert_offset=0, local_num_experts=None, seed=0
):
    """Pre-routed op arguments over a window of one stack; one seed's windows split one layer."""
    local = num_experts if local_num_experts is None else local_num_experts
    window = slice(local_expert_offset, local_expert_offset + local)
    stack = _weights(hidden, inter, num_experts, seed=hidden + inter + num_experts)
    g = torch.Generator(device=DEV).manual_seed(seed)
    hs = (2.0 * torch.randn(tokens, hidden, device=DEV, generator=g)).to(torch.float8_e4m3fn)
    # [H/128, T]: the transposed layout fp8_quantize_1x128 returns here.
    hs_scale = 0.5 + torch.rand(hidden // BLOCK, tokens, device=DEV, generator=g)
    logits = torch.randn(tokens, num_experts, device=DEV, generator=g)
    weights, ids = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
    return _kwargs(
        hs,
        hs_scale,
        tuple(t[window] for t in stack),
        local_expert_offset,
        local,
        num_experts,
        top_k,
        inter,
        topk_weights=weights.to(torch.bfloat16).contiguous(),
        topk_ids=ids.to(torch.int32).contiguous(),
    )


def _warm_on_side_stream(fn) -> None:
    """One eager call on a side stream before a capture, as `torch.cuda.graph` asks."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)


def _windows_sum(width, tokens):
    """A member's windows summed in fp32 pass the 512-expert gate; without any one they fail."""
    seed = 900 + tokens + width
    offsets = range(0, CKPT["num_experts"], width)
    whole = _args(tokens, **CKPT, seed=seed)
    parts = [
        fp8_block_scale_moe_runner(
            **_args(tokens, **CKPT, local_expert_offset=o, local_num_experts=width, seed=seed)
        )
        for o in offsets
    ]
    ref = fp8_block_scale_moe_runner.reference(**whole)
    _moe_compare(torch.stack([p.float() for p in parts]).sum(0).to(torch.bfloat16), ref)
    ids = whole["topk_ids"].long()
    for i, o in enumerate(offsets):
        if not ((ids >= o) & (ids < o + width)).any():
            continue
        short = torch.stack([p.float() for j, p in enumerate(parts) if j != i]).sum(0)
        with pytest.raises(AssertionError):
            _moe_compare(short.to(torch.bfloat16), ref)


def _pad_window(offset: int, width: int):
    return M._weights.ExpertWindow(*_stack_window(offset, width), offset=offset, count=width)


def _padded_rows(bucket: int, live: int, seed: int) -> torch.Tensor:
    """`[bucket, 2560]` bf16: `live` random rows, then the zero rows of a bucket's padding."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.zeros(bucket, 2560, dtype=torch.bfloat16, device=DEV)
    x[:live] = torch.randn(live, 2560, device=DEV, generator=g).to(torch.bfloat16)
    return x


def _padding_rows(offset, width):
    """A prefill graph's padding rows (`PrefillTarget._pad_mask`) route to expert -1 and come out
    zero, real rows bitwise unchanged, eager and replayed; unmasked they tie onto the lowest ids."""
    core = SimpleNamespace(topk=10, num_experts=512, moe_inter=640)
    g = torch.Generator(device=DEV).manual_seed(77)
    router = (0.02 * torch.randn(512, 2560, device=DEV, generator=g)).to(torch.bfloat16).t()
    win = _pad_window(offset, width)
    bucket, live = 2048, 1500
    x = _padded_rows(bucket, live, seed=5)
    pad_ids, _ = renorm_moe_routing_op(
        cublas_mm(x[live:], router), topk=10, output_dtype=torch.bfloat16
    )
    assert int(pad_ids.max()) < 10, "padding rows no longer tie onto the lowest expert ids"

    plain = M._routed_experts(core, x, router, win)
    mask = torch.unsqueeze(torch.arange(bucket, device=DEV) >= live, 1)
    masked = M._routed_experts(core, x, router, win, pad_mask=mask)
    assert torch.equal(masked[:live], plain[:live]), "the mask changed a real row"
    assert not masked[live:].any() and not plain[live:].any(), "a padding row is not zero"

    # As the prefill graph captures it: the mask from a device row count rewritten each step.
    live_dev = torch.full([1], live, dtype=torch.int32, device=DEV)
    xs = x.clone()

    def body():
        rows = torch.arange(bucket, dtype=torch.int32, device=DEV)
        return M._routed_experts(
            core, xs, router, win, pad_mask=torch.unsqueeze(rows >= live_dev, 1)
        )

    _warm_on_side_stream(body)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = body()
    for n, seed in ((live, 5), (700, 6)):
        xs.copy_(_padded_rows(bucket, n, seed))
        live_dev.fill_(n)
        graph.replay()
        torch.cuda.synchronize()
        eager = M._routed_experts(core, xs, router, win)
        assert torch.equal(out[:n], eager[:n]), f"live {n}: the replay changed a real row"
        assert not out[n:].any(), f"live {n}: a padding row is not zero"


@pytest.mark.parametrize(
    "kind, width, offset",
    [("sum", 128, 0), ("sum", 256, 0), ("pad", 512, 0), ("pad", 256, 0), ("pad", 256, 256)],
    ids=lambda v: str(v),
)
def test_moe_windows(kind, width, offset):
    """A member's MoE windows sum to the stack; a prefill graph's padding rows route to none."""
    if kind == "sum":
        _windows_sum(width, tokens=width)
    else:
        _padding_rows(offset, width)


# ------------------------------------------------------- moe_front_router_quant__decode ---


def _front_operands(rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 MoE rows whose 1x128 blocks span many octaves (one zero block), and a router."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(rows, 2560, device=DEV, generator=g)
    octaves = torch.randint(-24, 12, (rows, 20, 1), device=DEV, generator=g).float()
    x = (x.reshape(rows, 20, 128) * torch.exp2(octaves)).reshape(rows, 2560)
    x[0, :128] = 0.0
    router = 0.02 * torch.randn(512, 2560, device=DEV, generator=g)
    return x.to(torch.bfloat16).contiguous(), router.to(torch.bfloat16).contiguous()


def _coarse(logits: torch.Tensor) -> torch.Tensor:
    """Three values a row: exact ties decide most of the ranking."""
    return (logits.float().sign() * (logits.float().abs() > 0.5)).to(torch.bfloat16)


def _front_is_the_logits_routed_runner(rows, width, offset, ties):
    """`fp8_block_scale_moe_front` and its folded quantization are bitwise the logits-routed
    call and `fp8_quantize_1x128`; a capture replays on new rows (counters reset each launch)."""

    def operands(seed):
        x, router = _front_operands(rows, seed)
        return x, cublas_mm(x, router.t())

    def want(x, logits):
        xq, xsf = fp8_quantize_1x128(x, use_ue8m0=False)
        return fp8_block_scale_moe_runner(
            **_runner_kwargs(xq, xsf, offset, width, routing_logits=logits)
        )

    x, logits = operands(13 * rows + width + offset)
    if ties:
        logits = _coarse(logits)
    xq, xsf = fp8_quantize_1x128(x, use_ue8m0=False)
    weights = _stack_window(offset, width)
    geometry = (512, 10, 640, offset, width, 1)
    call = fp8_block_scale_moe_front(logits, xq, xsf, *weights, *geometry)
    assert call is not None
    routed = call(None)
    fq, fsf = torch.empty_like(xq), torch.empty_like(xsf)
    folded = fp8_block_scale_moe_front(logits, fq, fsf, *weights, *geometry)(x)
    ref = want(x, logits)
    torch.cuda.synchronize()
    assert torch.equal(routed, ref), f"{(routed != ref).sum().item()} of {ref.numel()} differ"
    assert torch.equal(folded, ref), f"{(folded != ref).sum().item()} of {ref.numel()} differ"
    assert torch.equal(fq.view(torch.uint8), xq.view(torch.uint8)) and torch.equal(fsf, xsf)

    static_x, static_logits = x.clone(), logits.clone()
    gq, gsf = torch.empty_like(xq), torch.empty_like(xsf)
    fp8_block_scale_moe_front(static_logits, gq, gsf, *weights, *geometry)(static_x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fp8_block_scale_moe_front(static_logits, gq, gsf, *weights, *geometry)(static_x)
    for seed in (1, 2):
        x2, logits2 = operands(1000 * seed + rows)
        static_x.copy_(x2)
        static_logits.copy_(logits2)
        graph.replay()
        ref2 = want(x2, logits2)
        torch.cuda.synchronize()
        assert torch.equal(out, ref2), f"replay {seed}: {(out != ref2).sum().item()} differ"


def _routed_experts_past_the_front_end(rows, offset, ties, monkeypatch):
    """Past `_MOE_FRONT_MAX_ROWS` decode routes in the runner front, bitwise the pre-routed call."""
    x, router = _front_operands(rows, 13 * rows + offset)
    if ties:
        # A router whose logits take three values a row: ties everywhere.
        router = (router.float().sign() * (router.float().abs() > 0.03) * 0.001).to(torch.bfloat16)
    window = _pad_window(offset, 256)
    core = SimpleNamespace(num_experts=512, topk=10, moe_inter=640, dp_size=1, moe_max_rows=16384)
    calls = []
    real = M.renorm_moe_routing_op

    def spy(*args, **kwargs):
        calls.append(args[0].shape[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(M, "renorm_moe_routing_op", spy)
    new = M._routed_experts(core, x, router.t(), window, mm=M._decode_projection)
    assert calls == [], "the logits-routed call launched the renorm routing"
    ids, w = real(M._decode_projection(x, router.t()), topk=10, output_dtype=x.dtype)
    xq, xsf = fp8_quantize_1x128(x, use_ue8m0=False)
    old = M._window_runner(core, window, xq, xsf, ids, w)
    torch.cuda.synchronize()
    assert torch.equal(new, old), f"{(new != old).sum().item()} of {new.numel()} elements differ"


_FRONT_WINDOWS = ((128, 384), (256, 256), (512, 0))
#: `(path, rows, window width, window offset, coarse logits)`.
# fmt: off
_FRONT_CASES = (
    [("front", r, w, o, t) for r in (1, 129, 576) for w, o in _FRONT_WINDOWS for t in (False, True)]
    + [("routed_experts", r, 256, o, t) for r in (96, 576) for o in (0, 256) for t in (False, True)]
)
# fmt: on


@pytest.mark.parametrize("path, rows, width, offset, ties", _FRONT_CASES, ids=lambda v: str(v))
def test_decode_moe_front_routes_as_renorm(path, rows, width, offset, ties, monkeypatch):
    """The decode MoE front end routes as `renorm_moe_routing_op` does, along each `path`."""
    if path == "front":
        _front_is_the_logits_routed_runner(rows, width, offset, ties)
    else:
        _routed_experts_past_the_front_end(rows, offset, ties, monkeypatch)


# ------------------------------------------------------------ moe_tpb_decode__decode ---


_TPB_BLOCKS: dict = {}


def _tpb_dims(rank: int) -> SimpleNamespace:
    """The loader's dims of tep4 rank `rank` with the block-major copy on."""
    return SimpleNamespace(
        moe_tpb=True, tp_rank=rank, num_experts=512, moe_inter=640, shared_inter=640,
        hidden=2560, dtype=torch.bfloat16,
    )  # fmt: skip


def _loaded(d, fake, names) -> list:
    """The loader's parameters `names` of trunk layer 0, filled from `fake` as `load` fills them."""
    entries = {e.name: e for e in M._weights.MODEL_WEIGHTS.WEIGHTS}
    out = []
    for name in names:
        e = entries[name]
        param = torch.empty(e.shape(d), dtype=e.dtype or d.dtype, device=DEV)
        sources = [(*s, e.transform) for s in e.sources(d, 0, "")]
        M._weights.MODEL_WEIGHTS.fill(param, sources, fake, d)
        out.append(param)
    return out


def _tpb_blocks(rank: int):
    """Tep4 rank `rank`'s block-major routed experts as the loader lays them out from a
    checkpoint holding the stack `_weights` draws (rows `[up ; gate]`). Cached per rank."""
    if rank not in _TPB_BLOCKS:
        w1, w1s, w2, w2s = _weights(2560, 640, 512, seed=2560 + 640 + 512)
        p = f"{M._weights._trunk_mlp(0)}.experts"
        fake = {}
        for e in range(512):
            fake.update({
                f"{p}.{e}.up_proj.weight": w1[e, :640],
                f"{p}.{e}.gate_proj.weight": w1[e, 640:],
                f"{p}.{e}.down_proj.weight": w2[e],
                f"{p}.{e}.up_proj.weight_scale_inv": w1s[e, :5],
                f"{p}.{e}.gate_proj.weight_scale_inv": w1s[e, 5:],
                f"{p}.{e}.down_proj.weight_scale_inv": w2s[e],
            })  # fmt: skip
        names = ("tpb_w1", "tpb_s1", "tpb_w2", "tpb_s2")
        w1, s1, w2, s2 = _loaded(_tpb_dims(rank), fake, names)
        _TPB_BLOCKS[rank] = _tpb.BlockExperts(w1, s1, w2, s2, rank)
    return _TPB_BLOCKS[rank]


def _tpb_shared_blocks(gate, up, dn, rank: int):
    """Tep4 rank `rank`'s shared-expert slice `(gu, dn)` as the loader lays it out."""
    p = f"{M._weights._trunk_mlp(0)}.shared_expert"
    fake = {f"{p}.gate_proj.weight": gate, f"{p}.up_proj.weight": up, f"{p}.down_proj.weight": dn}
    return tuple(_loaded(_tpb_dims(rank), fake, ("tpb_sh_gu", "tpb_sh_dn")))


def _tpb_shared(rows: int, seed: int):
    """A MoE site's bf16 rows and a bf16 shared expert: gate / up rows `[640, 2560]`, the
    gate-logit row `[2560]` and the down projection `[2560, 640]`."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(rows, 2560, device=DEV, generator=g)
    x = (x / x.abs().amax(-1, keepdim=True)).to(torch.bfloat16).contiguous()
    gate = (0.02 * torch.randn(640, 2560, device=DEV, generator=g)).to(torch.bfloat16)
    up = (0.02 * torch.randn(640, 2560, device=DEV, generator=g)).to(torch.bfloat16)
    gl = (0.02 * torch.randn(2560, device=DEV, generator=g)).to(torch.bfloat16).contiguous()
    dn = (0.02 * torch.randn(2560, 640, device=DEV, generator=g)).to(torch.bfloat16)
    return x, gate, up, gl, dn


def _unfused_shared(x, gate, up, gl, dn):
    """`(sigmoid(gate logit), shared)` of the unfused bf16 path, in fp32."""
    with true_fp32_matmul():
        gugate = (x.float() @ torch.cat([gate, up]).float().t()).to(torch.bfloat16).float()
        act = (
            (torch.nn.functional.silu(gugate[:, :640]) * gugate[:, 640:]).to(torch.bfloat16).float()
        )
        shared = (act @ dn.float().t()).to(torch.bfloat16).float()
        logit = (x.float() @ gl.float()).to(torch.bfloat16).float().unsqueeze(1)
    return torch.sigmoid(logit), shared


def _tpb_blocks_dealt():
    """The four ranks' 640 blocks are every (expert, block) of the 512 x 5 exactly once, each rank
    holds a block of every expert, and `weights.tpb_blocks` agrees with the op's `block_ids`."""
    seen = set()
    for r in range(4):
        d = SimpleNamespace(moe_tpb=True, tp_rank=r, num_experts=512, moe_inter=640)
        blocks = M._weights.tpb_blocks(d)
        e, b = _tpb.block_ids(r)
        assert blocks == list(zip(e, b))
        assert len(blocks) == 640 and {x for x, _ in blocks} == set(range(512))
        assert all((x + y) % 4 == r for x, y in blocks)
        seen |= set(blocks)
    assert seen == {(x, y) for x in range(512) for y in range(5)}


def _tpb_window(rank: int, shared) -> "M._weights.ExpertWindow":
    """Tep4 rank `rank`'s 128-expert window with its block-major copy and shared-expert slice."""
    bl = _tpb_blocks(rank)
    gate, up, gl, dn = shared
    sh_gu, sh_dn = _tpb_shared_blocks(gate, up, dn, rank)
    bw = M._weights.BlockWindow(bl.w1, bl.s1, bl.w2, bl.s2, rank, sh_gu, gl, sh_dn)
    return _pad_window(128 * rank, 128)._replace(blocks=bw)


def _moe_block_folds_shared(rows, monkeypatch):
    """A deferred tep4 decode step of `_MOE_TPB_SHARED_MIN_ROWS` (5) to 8 rows folds each rank's
    shared-expert slice into its block launch, the four partials summing into the gate of the
    unfused `routed + sigmoid(gate) * shared`. A 3-row step keeps the side-stream shared expert."""
    x, router = _front_operands(rows, 57 + rows)
    x = (x.float() / x.float().abs().amax(dim=-1, keepdim=True)).to(torch.bfloat16).contiguous()
    _, gate, up, gl, dn = _tpb_shared(rows, 91 + rows)
    gug = torch.zeros(1288, 2560, dtype=torch.bfloat16, device=DEV)
    gug[:640], gug[640:1280], gug[1280] = gate, up, gl
    folded_calls = []
    real = M.moe_tpb_decode

    def spy(*args, **kwargs):
        folded_calls.append(
            len(args) > 4 and args[4] is not None or kwargs.get("shared") is not None
        )
        return real(*args, **kwargs)

    monkeypatch.setattr(M, "moe_tpb_decode", spy)

    def block(rank):
        core = SimpleNamespace(
            num_experts=512, topk=10, moe_inter=640, shared_inter=640, dp_size=1,
            tp_sum=lambda t: t, _side_stream=torch.cuda.Stream(),
            _side_fork=torch.cuda.Event(), _side_join=torch.cuda.Event(),
        )  # fmt: skip
        L = SimpleNamespace(
            router=router.t(),
            experts=_tpb_window(rank, (gate, up, gl, dn)),
            sh_gug=gug.t(),
            sh_dn=dn.t(),
        )
        return M._moe_block(core, x, L, None, mm=M._decode_projection, defer=True)

    out = [block(r) for r in range(4)]
    torch.cuda.synchronize()
    fold = rows >= M._MOE_TPB_SHARED_MIN_ROWS
    assert folded_calls == [fold] * 4, folded_calls
    # The folded partials already carry sigmoid(gate) * shared; the unfolded block returns it apart.
    got = sum(p.float() for p, _, _ in out)
    if fold:
        assert all(g is None and s is None for _, g, s in out), "a folded block returned a shared"
    else:
        _, g0, s0 = out[0]
        got = got + torch.sigmoid(g0.float()) * s0.float()
    scale, shared = _unfused_shared(x, gate, up, gl, dn)
    logits = moe_front_router_quant(x, router)[0]
    ids, wts = renorm_moe_routing_op(logits, topk=10, output_dtype=torch.bfloat16)
    xq, xsf = fp8_quantize_1x128(x, use_ue8m0=False)
    args = _runner_kwargs(xq, xsf, 0, 512, topk_ids=ids, topk_weights=wts)
    with true_fp32_matmul():
        ref_routed = fp8_block_scale_moe_runner.reference(**args).float()
    _moe_compare(got.to(torch.bfloat16), (ref_routed + scale * shared).to(torch.bfloat16))


_TPB_CASES = [("moe_block", rows) for rows in (3, 5, 8)] + [("blocks_dealt", 0)]


@pytest.mark.parametrize("case, rows", _TPB_CASES, ids=lambda v: str(v))
def test_tpb_decode_moe(case, rows, monkeypatch):
    """The TPB decode experts in this ModelCore: the shared-expert fold and the loader's block deal."""
    if case == "moe_block":
        _moe_block_folds_shared(rows, monkeypatch)
    else:
        _tpb_blocks_dealt()
