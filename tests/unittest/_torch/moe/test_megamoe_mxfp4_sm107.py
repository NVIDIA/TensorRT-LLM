# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MegaMoE CuteDSL on MXFP4 weights with MXFP8 activations, ``trtllm.cutedsl.mega_moe_mxf8f6f4.w4a8_mxfp4_mxfp8``."""

import pickle
import sys
from typing import Optional

import cloudpickle
import pytest
import torch
import torch.nn.functional as F
from mpi4py import MPI
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
    megamoe_activation_sf_bytes_per_row,
)
from tensorrt_llm._torch.moe.fused_moe import SwigluActivation, create_moe
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERunContext
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as nvfp4_backend
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl_mxfp4 as mx
from tensorrt_llm._torch.moe.fused_moe.routing import DeepSeekV4MoeRoutingMethod
from tensorrt_llm._utils import get_sm_version, mpi_allgather, mpi_rank, mpi_world_size
from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_TACTIC = "mega_moe_mxf8f6f4"
_WORLD_SIZE = 4
# The layer's DeepSeek-V4 routing serves 256 or 384 experts at top-6: 64 per rank at EP4.
_EXPERTS = 256
_TOP_K = 6
_HIDDEN = 5120
_INTER = 2304
_CLAMP = 10.0
_SCALING = 1.5
_ROWS = (48, 276, 768)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_SM107 = torch.cuda.is_available() and get_sm_version() == 107

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


# References


def _ue8m0_up(amax: torch.Tensor) -> torch.Tensor:
    """UE8M0 exponent of ``amax / 448``, rounded up (the staging's ``cvt.rp.ue8m0``), at most 254."""
    bits = (amax.float() / 448.0).contiguous().view(torch.int32)
    return torch.clamp((bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32), max=254)


def _mxfp8(x: torch.Tensor):
    """(E4M3 bytes, UE8M0 exponents) of ``x`` [rows, k] in blocks of 32."""
    rows, k = x.shape
    blocks = x.float().view(rows, k // 32, 32)
    amax = blocks.abs().amax(-1)
    e8 = _ue8m0_up(amax)
    encode = torch.where(amax > 0, torch.exp2(127.0 - e8.float()), torch.zeros_like(amax))
    q = (blocks * encode.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q.view(rows, k).view(torch.uint8), e8.to(torch.uint8)


def _mxfp8_roundtrip(x: torch.Tensor) -> torch.Tensor:
    q, e8 = _mxfp8(x)
    rows, k = x.shape
    value = q.view(torch.float8_e4m3fn).float().view(rows, k // 32, 32)
    return (value * torch.exp2(e8.float() - 127.0).unsqueeze(-1)).view(rows, k)


def _dequant_mxfp4(codes: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    p = codes.view(torch.uint8)
    nibbles = torch.stack([p & 0xF, p >> 4], dim=-1).reshape(p.shape[0], -1).long()
    magnitude = torch.tensor(_E2M1, device=p.device)[nibbles & 7]
    value = torch.where((nibbles & 8) != 0, -magnitude, magnitude)
    return value * torch.exp2(exponents.view(torch.uint8).float() - 127.0).repeat_interleave(
        32, dim=1
    )


# Staging row widths (no GPU)


# Selection, gates, ladder and packing (no GPU)


@pytest.mark.cpu_only
@pytest.mark.parametrize("slots, inter, hidden", [(3, 128, 256), (2, 256, 512)])
def test_packing_moves_the_checkpoint_bytes_only(slots, inter, hidden):
    gen = torch.Generator().manual_seed(11)
    w3_w1 = torch.randint(0, 256, (slots, 2 * inter, hidden // 2), generator=gen, dtype=torch.uint8)
    w3_w1_sf = torch.randint(
        100, 140, (slots, 2 * inter, hidden // 32), generator=gen, dtype=torch.uint8
    )
    w2 = torch.randint(0, 256, (slots, hidden, inter // 2), generator=gen, dtype=torch.uint8)
    w2_sf = torch.randint(100, 140, (slots, hidden, inter // 32), generator=gen, dtype=torch.uint8)
    fc1, fc1_sf, fc2, fc2_sf = mx.pack_mxfp4_megamoe_weights(w3_w1, w3_w1_sf, w2, w2_sf)
    assert fc1.dtype == fc1_sf.dtype == fc2.dtype == fc2_sf.dtype == torch.uint8
    assert fc1_sf.shape == (slots, mx._fc1_sf_atoms(2 * inter, hidden))
    assert fc2_sf.shape == (slots, mx._fc2_sf_atoms(hidden, inter))
    # FC1: 16 gate (w1) rows, then the 16 matching up (w3) rows; the checkpoint holds up rows first.
    groups = fc1.view(slots, inter // 16, 2, 16, hidden // 2)
    assert torch.equal(groups[:, :, 0].reshape(slots, inter, -1), w3_w1[:, inter:])
    assert torch.equal(groups[:, :, 1].reshape(slots, inter, -1), w3_w1[:, :inter])
    assert torch.equal(fc2, w2)

    def unblock(atoms, rows, cols):
        blocked = atoms.view(slots, rows // 128, cols // 4, 32, 4, 4)
        return blocked.permute(0, 1, 4, 3, 2, 5).reshape(slots, rows, cols)

    sf = unblock(fc1_sf, 2 * inter, hidden // 32).view(slots, inter // 16, 2, 16, hidden // 32)
    assert torch.equal(sf[:, :, 0].reshape(slots, inter, -1), w3_w1_sf[:, inter:])
    assert torch.equal(sf[:, :, 1].reshape(slots, inter, -1), w3_w1_sf[:, :inter])
    assert torch.equal(unblock(fc2_sf, hidden, inter // 32), w2_sf)


# Staging (one GPU)


@pytest.mark.skipif(not _SM107, reason="needs an SM107 GPU")
@pytest.mark.parametrize("rows, bucket", [(37, 64), (0, 32), (128, 128), (200, 256), (600, 640)])
@pytest.mark.parametrize("table", ["routes", "one_copy_table", "replica_table"])
def test_staging_writes_the_reference_mxfp8_rows(rows, bucket, table):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(rows + bucket)
    x = (torch.randn(rows, _HIDDEN, generator=gen, device=device) * 3.0).to(torch.bfloat16)
    if rows:
        x[0, :64] = 0  # all-zero blocks
        x[-1, 32:64] = 1e-30  # subnormal-scale block
        x[rows // 2, :32] = 30000.0
    ids = torch.randint(
        0, _EXPERTS, (rows, _TOP_K), generator=gen, device=device, dtype=torch.int32
    )
    if rows:
        ids[rows // 2, 1] = -1  # a dropped route stays -1 through every table
    weights = torch.rand(rows, _TOP_K, generator=gen, device=device)
    sf_cols = megamoe_activation_sf_bytes_per_row(_HIDDEN, mx.QUANT_KIND)
    act = torch.full((bucket, _HIDDEN), 0xEE, dtype=torch.uint8, device=device)
    act_sf = torch.full((bucket, sf_cols), 0xEE, dtype=torch.uint8, device=device)
    out_ids = torch.full((bucket, _TOP_K), 77, dtype=torch.int32, device=device)
    out_w = torch.full((bucket, _TOP_K), 7.0, dtype=torch.float32, device=device)
    want_ids = ids
    live_ids = ids.clamp(min=0)
    if table == "one_copy_table":
        # A one-copy placement's expert -> slot table: the staging writes the slots that the backend's
        # slots_of_experts launch would.
        placement = torch.randperm(_EXPERTS, generator=gen, device=device).tolist()
        slots = nvfp4_backend._slot_table(placement).to(device)
        mx.stage_mxfp8_inputs(
            x, ids, weights, act, act_sf, out_ids, out_w, slot_table=slots, num_experts=_EXPERTS
        )
        want_ids = torch.index_select(slots, 0, live_ids.reshape(-1)).view(ids.shape)
    elif table == "replica_table":
        # Every expert in two slots: the staging picks the copy the backend's routing launch would.
        placement = torch.randperm(2 * _EXPERTS, generator=gen, device=device) % _EXPERTS
        slots = nvfp4_backend.replica_slot_table(placement.tolist(), _EXPERTS, 0).to(device)
        mx.stage_mxfp8_inputs(
            x, ids, weights, act, act_sf, out_ids, out_w, slot_table=slots, num_experts=_EXPERTS
        )
        want_ids = nvfp4_backend._replica_slots(slots, live_ids, _EXPERTS)
    else:
        mx.stage_mxfp8_inputs(x, ids, weights, act, act_sf, out_ids, out_w)
    want_ids = torch.where(ids >= 0, want_ids, -1)
    torch.cuda.synchronize()
    assert torch.equal(out_ids[:rows], want_ids) and bool((out_ids[rows:] == -1).all())
    assert torch.equal(out_w[:rows], weights) and bool((out_w[rows:] == 0).all())
    if rows:
        q, e8 = _mxfp8(x)
        assert torch.equal(act[:rows], q)
        assert torch.equal(act_sf[:rows, : _HIDDEN // 32], e8)
        # The engine's own MXFP8 quantization (linear scale rows) writes the same bytes.
        stock_q, stock_sf = torch.ops.trtllm.mxfp8_quantize(x, False, alignment=32)
        assert torch.equal(act[:rows], stock_q.view(torch.uint8))
        assert torch.equal(
            act_sf[:rows, : _HIDDEN // 32],
            stock_sf.view(torch.uint8).reshape(rows, -1)[:, : _HIDDEN // 32],
        )
    # Rows past the live ones are the kernel's padding: never written.
    assert bool((act[rows:] == 0xEE).all())


# The layer: EP1 on one SM107 GPU, EP4 on four


def _assert_on_all_ranks(problem: Optional[str]) -> None:
    problems = mpi_allgather(problem) if mpi_world_size() > 1 else [problem]
    assert not any(problems), problems


def _rel_rms(value: torch.Tensor, reference: torch.Tensor) -> float:
    error = (value.float() - reference).pow(2).mean().sqrt()
    return (error / reference.pow(2).mean().sqrt()).item()


def _experts(num_experts: int, device) -> dict:
    """Checkpoint-style MXFP4 experts (identical on every rank), keyed as the MoE loader reads them."""
    gen = torch.Generator(device=device).manual_seed(4101)
    weights = {}
    for expert in range(num_experts):
        for proj, (n, k) in (
            ("w1", (_INTER, _HIDDEN)),
            ("w3", (_INTER, _HIDDEN)),
            ("w2", (_HIDDEN, _INTER)),
        ):
            weights[f"{expert}.{proj}.weight"] = torch.randint(
                0, 256, (n, k // 2), generator=gen, device=device, dtype=torch.uint8
            )
            weights[f"{expert}.{proj}.weight_scale"] = torch.randint(
                119, 126, (n, k // 32), generator=gen, device=device, dtype=torch.uint8
            )
    return weights


def _reference(
    weights: dict, x: torch.Tensor, ids: torch.Tensor, scales: torch.Tensor, quantized: bool
):
    """The routed experts in FP32: on MXFP8 inputs (both GEMMs, ``quantized``) or on the BF16 rows themselves."""
    xf = _mxfp8_roundtrip(x) if quantized else x.float()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for expert in ids.unique().tolist():
        rows, picks = torch.where(ids == expert)
        w1, w3, w2 = (
            _dequant_mxfp4(weights[f"{expert}.{p}.weight"], weights[f"{expert}.{p}.weight_scale"])
            for p in ("w1", "w3", "w2")
        )
        gate = (xf[rows] @ w1.t()).clamp(max=_CLAMP)
        up = (xf[rows] @ w3.t()).clamp(-_CLAMP, _CLAMP)
        act = F.silu(gate) * up
        if quantized:
            act = _mxfp8_roundtrip(act)
        out.index_add_(0, rows, (act @ w2.t()) * scales[rows, picks, None].float())
    return out


def _build_layer(rank: int, world_size: int, num_experts: int, max_tokens: int):
    device = torch.device("cuda", rank)
    mapping = Mapping(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        moe_tp_size=1,
        enable_attention_dp=world_size > 1,
    )
    model_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["DeepseekV41ForCausalLM"],
            hidden_size=_HIDDEN,
            intermediate_size=_INTER,
            num_experts=num_experts,
            torch_dtype=torch.bfloat16,
        ),
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8, group_size=32),
        moe_backend="MEGAMOE_CUTEDSL",
        moe_tactic=_TACTIC,
        max_num_tokens=max_tokens,
        moe_max_num_tokens=max_tokens,
    )
    cpu = torch.device("cpu")  # the layer is built under a CUDA default device
    seed = torch.Generator(cpu).manual_seed(7)
    bias = torch.randn(num_experts, generator=seed, device=cpu).to(device) * 0.1
    routing = DeepSeekV4MoeRoutingMethod(
        top_k=_TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=_SCALING,
        callable_e_score_correction_bias=lambda: bias,
        callable_tid2eid=lambda: None,
        is_hashed=False,
    )
    moe = create_moe(
        routing_method=routing,
        model_config=model_config,
        reduce_results=False,
        layer_idx=43,
        activation=SwigluActivation(clamp=_CLAMP),
    )
    weights = _experts(num_experts, device)
    local = {}
    per_rank = num_experts // world_size
    for expert in range(rank * per_rank, (rank + 1) * per_rank):
        for key in ("w1", "w2", "w3"):
            for kind in ("weight", "weight_scale"):
                local[f"{expert}.{key}.{kind}"] = weights[f"{expert}.{key}.{kind}"]
    moe.load_weights([local])
    moe.post_load_weights()
    return moe, routing, weights


def _poison_padding(backend, bucket: int, live: int) -> None:
    """NaN bytes in every staging row past the live ones (E4M3 0xFF / UE8M0 0xFF), which no route reads."""
    bufs = backend._bucket_buffers(bucket, torch.device("cuda", torch.cuda.current_device()))
    bufs.activation[live:].fill_(0xFF)
    bufs.activation_sf[live:].fill_(0xFF)


def _check_layer(rank: int, world_size: int, num_experts: int, patterns, routed: bool) -> None:
    """Every pattern (each rank's rows) against the FP32 references, a repeat, NaN-poisoned padding rows, then a CUDA
    graph replay against eager."""
    device = torch.device("cuda", rank)
    max_tokens = 1024
    with torch.device(device), torch.inference_mode():
        moe, routing, weights = _build_layer(rank, world_size, num_experts, max_tokens)
        backend = moe.backend
        _assert_on_all_ranks(
            None
            if isinstance(backend, mx.TrtllmCutedslMegaMoeW4a8Mxfp4Mxfp8Impl)
            else f"built {type(backend).__name__}"
        )
        _assert_on_all_ranks(
            None
            if backend._maxt_buckets == [32, 64, 128, 192, 256, 384, 512, 640, 768, 1024]
            else f"ladder {backend._maxt_buckets}"
        )
        # The loaded copies are released; the kernel reads only the packed ones.
        _assert_on_all_ranks(None if backend.w3_w1_weight.numel() == 0 else "raw experts kept")
        gen = torch.Generator(device=device).manual_seed(100 + rank)

        def routes(rows):
            if routed:
                return (torch.randn(rows, num_experts, generator=gen, device=device) * 2.0).float()
            ids = torch.rand(rows, num_experts, generator=gen, device=device).topk(_TOP_K).indices
            scales = torch.rand(rows, _TOP_K, generator=gen, device=device) * _SCALING
            return ids.to(torch.int32), scales

        def run(x, route, counts):
            if routed:
                return moe(x, route, all_rank_num_tokens=counts)
            ids, scales = route
            backend.set_adaptive_launch_tokens(max(counts), output_dtype=torch.bfloat16)
            context = MoERunContext(
                token_selected_experts=ids,
                token_final_scales=scales,
                x=x,
                x_sf=None,
                output_dtype=torch.bfloat16,
            )
            return backend.run_moe(context)

        for counts in patterns:
            rows = counts[rank]
            raw = torch.randn(rows, _HIDDEN, generator=gen, device=device)
            x = (raw / raw.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6) * 0.2).to(
                torch.bfloat16
            )
            route = routes(rows)
            out = run(x, route, counts).clone()
            again = run(x, route, counts).clone()
            bucket = backend._select_launch_max_tokens(max(counts))
            _poison_padding(backend, bucket, rows)
            poisoned = run(x, route, counts).clone()
            problems = []
            if not torch.equal(out, again):
                problems.append("no repeat")
            if not torch.equal(out, poisoned):
                problems.append(f"NaN padding rows of bucket {bucket} changed the output")
            if rows:
                ids, scales = routing.apply(route) if routed else route
                same = _rel_rms(out, _reference(weights, x, ids, scales, quantized=True))
                fp32 = _rel_rms(out, _reference(weights, x, ids, scales, quantized=False))
                # The bf16 output and FP32 accumulation order against the same quantization; the MXFP8 activations
                # against FP32 (W4A8's own error).
                if not same < 1.5e-2:
                    problems.append(f"rel RMS {same} against FP32 on the same quantization")
                if not fp32 < 0.08:
                    problems.append(f"rel RMS {fp32} against FP32")
                if not bool(torch.isfinite(out).all()):
                    problems.append("non-finite output")
            _assert_on_all_ranks(f"{counts}: {problems}" if problems else None)

        counts = [_ROWS[1]] * world_size
        x_static = (
            torch.randn(counts[rank], _HIDDEN, generator=gen, device=device).to(torch.bfloat16)
            * 0.2
        )
        route_static = routes(counts[rank])
        run(x_static, route_static, counts)  # compile and fence eagerly
        graph, slot = torch.cuda.CUDAGraph(), torch.empty_like(x_static)
        with torch.cuda.graph(graph):
            slot.copy_(run(x_static, route_static, counts))
        for _ in range(3):
            x_static.normal_(generator=gen).mul_(0.2)
            fresh = routes(counts[rank])
            if routed:
                route_static.copy_(fresh)
            else:
                for static, value in zip(route_static, fresh):
                    static.copy_(value)
            graph.replay()
            eager = run(x_static, route_static, counts).clone()
            torch.cuda.synchronize()
            _assert_on_all_ranks(
                None if torch.equal(slot, eager) else "graph replay differs from eager"
            )


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(not _SM107, reason="MegaMoE CuteDSL MXFP4 runs on SM107")
def test_ep1_layer_against_fp32() -> None:
    """One rank holding 24 experts (the DSpark draft's slots per rank at DEP16), at rows of every bucket band."""
    torch.cuda.set_device(0)
    patterns = [[rows] for rows in (1, 48, 276, 512, 600, 700, 1000)]
    _check_layer(0, 1, 24, patterns, routed=False)


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths


def _ep4_worker() -> None:
    rank, world_size = mpi_rank(), mpi_world_size()
    torch.cuda.set_device(rank)
    patterns = [[rows] * world_size for rows in _ROWS] + [[276, 0, 100, 1], [700, 513, 0, 769]]
    _check_layer(rank, world_size, _EXPERTS, patterns, routed=True)


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"Requires {_WORLD_SIZE} GPUs",
)
@pytest.mark.skipif(not _SM107, reason="MegaMoE CuteDSL MXFP4 runs on SM107")
def test_ep4_layer_against_fp32() -> None:
    if mpi_world_size() > 1:
        pytest.skip("Spawns its own worker processes")
    with create_mpi_pool_executor(
        max_workers=_WORLD_SIZE, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        futures = [executor.submit(_ep4_worker) for _ in range(_WORLD_SIZE)]
        for future in futures:
            future.result()
