# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``prerouted_p2t_spread_pad`` on one SM100-family GPU (sm_100 / sm_103 / sm_107): the padded p2t rows it writes,
and bits everywhere else.

With the lever (``ring_buddy_assign.configure(p2t_spread_pad=True)``) the TP8 ring-buddy table writer also writes
the padded rows of every expert's last tile in the prerouted ``p2t`` (permuted row -> token): padded row ``q`` names
token ``q % rows``. Off, those rows keep whatever the buffer held. On every rank of 8, on the count rule and on
``tep8_tile_placement``'s rule, at 9..256 rows (8 / 16 / 32-token tiles):

* the ids, BF16 weights, stats, ``nnc`` / ``tnp`` and the ``nnc`` CTAs' ``c2b`` / ``c2m`` equal the lever-off
  call's bit for bit, and so does which slots are this rank's (``e2p >= 0``); a slot's row within its expert is
  arrival order (CTA atomics) in either call, so rows are compared through each call's own ``e2p``;
* ``p2t[:tnp]`` is exactly: every slot's row -> its token, every other row -> row % rows;
* the first call with the fill logs ``M_P2T_SPREAD_PAD_ARMED`` once per process (the in-server guard's line);
* the prerouted FP4 expert op (skipped on a build without it) gives every slot of this rank the same output row,
  bit for bit, slot by slot, on the lever's tables, on the lever-off tables, and on the lever-off tables with every
  padded row naming token 0 (the hot spot's content).
"""

import importlib

import pytest
import torch

try:  # registers the trtllm ops (torch.ops.trtllm.*) before the skip conditions below read them
    import tensorrt_llm  # noqa: F401
except ImportError:  # a build without the package: the op test skips
    pass

_TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
)


def _supported() -> bool:
    # The table writer is a Triton program (PDL via griddepcontrol) with no arch-pinned code, and the
    # prerouted FP4 expert op is a TRTLLM-gen kernel (SM100 family): any SM100-family GPU runs both,
    # so the GB300 (sm_103) stage covers this file as well as a VR (sm_107) one.
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(
    not _supported(), reason="the ring-buddy tables and prerouted experts run on SM100f"
)

EXPERTS, TOP_K, WINDOW = 256, 8, 64
ROWS = [9, 16, 33, 41, 64, 65, 96, 128, 129, 192, 256]


def _module(name: str):
    return importlib.import_module(f"{_TARGET}.{name}")


def _routing(rows: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    sel = torch.stack(
        [torch.randperm(EXPERTS, device="cuda", generator=g)[:TOP_K] for _ in range(rows)]
    ).to(torch.int32)
    w = torch.softmax(torch.randn(rows, TOP_K, device="cuda", generator=g), -1).float()
    return sel.contiguous(), w.contiguous()


def _tables(rba, sel, w, rank, tile, spread, tilew):
    band = dict(tile_placement=tilew, tile_min_rows=33, tile_max_rows=256)  # x306's band when tilew
    try:
        rba.configure(p2t_spread_pad=spread, **band)
        out = rba.ring_buddy_assign(sel, w, rank, True, None, ranks=8, meta_tile=tile)
    finally:
        rba.configure()
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("tilew", [False, True])
@pytest.mark.parametrize("rows", ROWS)
def test_the_spread_pad_changes_only_the_padded_p2t_rows(rows, tilew):
    rba = _module("ops.moe.ring_buddy_assign")
    rb = _module("kernels.replicated_experts.ring_buddy")
    if rows * TOP_K > rba.MAX_SLOTS:
        pytest.skip(f"{rows} rows exceed the table writer's {rba.MAX_SLOTS} slots")
    tile = rb._prerouted_tile(rows)
    for seed in (1, 2):
        sel, w = _routing(rows, 7000 + 10 * rows + seed)
        for rank in range(8):
            la, wa, sa, ma = _tables(rba, sel, w, rank, tile, False, tilew)
            lb, wb, sb, mb = _tables(rba, sel, w, rank, tile, True, tilew)
            assert torch.equal(la, lb) and torch.equal(sa, sb), (rows, rank)
            assert torch.equal(wa.view(torch.int16), wb.view(torch.int16)), (rows, rank)
            nnc, tnp = int(ma["nnc"][0]), int(ma["tnp"][0])
            assert int(mb["nnc"][0]) == nnc and int(mb["tnp"][0]) == tnp == nnc * tile, (rows, rank)
            assert torch.equal(ma["c2b"][:nnc], mb["c2b"][:nnc]), (rows, rank)
            assert torch.equal(ma["c2m"][:nnc], mb["c2m"][:nnc]), (rows, rank)
            ea, eb = ma["e2p"].reshape(-1), mb["e2p"].reshape(-1)
            assert torch.equal(ea >= 0, eb >= 0), (rows, rank)
            slots = torch.nonzero(ea >= 0).flatten()
            tokens = (slots // TOP_K).to(torch.int32)
            assert torch.equal(ma["p2t"][ea[slots].long()], tokens), (rows, rank)
            want = torch.arange(tnp, device="cuda", dtype=torch.int32) % rows
            want[eb[slots].long()] = tokens
            assert torch.equal(mb["p2t"][:tnp], want), (rows, rank)


def test_the_first_filled_call_logs_the_armed_line_once(monkeypatch):
    """The in-server guard counts ``M_P2T_SPREAD_PAD_ARMED`` on every rank: one line per process, at the first
    table-writing call with the fill, naming the rank; none while the lever is off."""
    from tensorrt_llm.logger import logger

    rba = _module("ops.moe.ring_buddy_assign")
    rb = _module("kernels.replicated_experts.ring_buddy")
    lines = []
    monkeypatch.setattr(logger, "info", lambda msg, *a, **k: lines.append(str(msg)))
    monkeypatch.setattr(rba, "_P2T_SPREAD_ARMED", [False])
    sel, w = _routing(64, 11)
    _tables(rba, sel, w, 3, rb._prerouted_tile(64), False, False)
    assert not [x for x in lines if rba.P2T_SPREAD_ARMED_LINE in x]
    for rows in (64, 96):
        sel, w = _routing(rows, 12)
        _tables(rba, sel, w, 3, rb._prerouted_tile(rows), True, False)
    armed = [x for x in lines if rba.P2T_SPREAD_ARMED_LINE in x]
    assert rba.P2T_SPREAD_ARMED_LINE == "M_P2T_SPREAD_PAD_ARMED"
    assert len(armed) == 1 and "rank 3" in armed[0] and "64 rows" in armed[0], armed


HIDDEN, INTER = 4096, 4096  # the served expert shape (and the 1-GPU S1 bench's)
X_SF = 448 * 6 / 4.0


def _expert_weights(local, slots):
    """Random NVFP4 expert weights for the TRTLLM MoE's ``load_weights`` (one dict, every slot)."""
    weights, one = {}, torch.ones((), device="cuda")
    g = torch.Generator(device="cuda")
    for s in local:
        g.manual_seed(7 + int(s))
        w1, w3 = (
            torch.randn((INTER, HIDDEN), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05
            for _ in range(2)
        )
        w2 = torch.randn((HIDDEN, INTER), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05
        s13 = (448 * 6) / torch.maximum(w1.abs().max(), w3.abs().max()).float()
        s2 = (448 * 6) / w2.abs().max().float()
        for name, t, scale, rows in (
            ("w1", w1, s13, INTER),
            ("w3", w3, s13, INTER),
            ("w2", w2, s2, HIDDEN),
        ):
            q, sf = torch.ops.trtllm.fp4_quantize(t, scale, 16, False, False)
            weights[f"{s}.{name}.weight"] = q
            weights[f"{s}.{name}.weight_scale"] = sf.view(rows, -1).view(torch.float8_e4m3fn)
            weights[f"{s}.{name}.weight_scale_2"] = 1.0 / scale
    for s in range(slots):
        for name in ("w1", "w2", "w3"):
            weights[f"{s}.{name}.input_scale"] = (
                64.0 / 2688.0 if name == "w2" else 1.0 / X_SF
            ) * one
            weights.setdefault(f"{s}.{name}.weight_scale_2", one * 1e-3)
    return weights


def _experts(rank, max_rows):
    """Rank ``rank``'s TRTLLM NVFP4 MoE of the two-window ring (EP8 over 2 x 256 slots), loaded."""
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod, create_moe
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

    pc = PretrainedConfig()
    pc.num_experts, pc.hidden_size, pc.intermediate_size = 2 * EXPERTS, HIDDEN, INTER
    pc.torch_dtype = torch.bfloat16
    mapping = Mapping(
        world_size=8, rank=rank, gpus_per_node=4, tp_size=8, moe_tp_size=1, moe_ep_size=8,
        enable_attention_dp=False,
    )  # fmt: skip
    config = ModelConfig(
        pretrained_config=pc, mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16), moe_backend="TRTLLM",
        moe_disable_finalize_fusion=False, max_num_tokens=max_rows, moe_max_num_tokens=max_rows,
        use_cuda_graph=True,
    )  # fmt: skip
    moe = create_moe(
        routing_method=RenormalizeMoeRoutingMethod(top_k=TOP_K), reduce_results=False,
        model_config=config,
    )  # fmt: skip
    if hasattr(moe, "create_weights"):
        try:
            moe.create_weights()
        except Exception:  # noqa: BLE001 - created already
            pass
    moe.load_weights([_expert_weights(list(moe.initial_local_expert_ids), 2 * EXPERTS)])
    moe.post_load_weights()
    moe.cuda(f"cuda:{torch.cuda.current_device()}")
    return moe.backend


@pytest.mark.skipif(
    not hasattr(torch.ops.trtllm, "fp4_block_scale_moe_prerouted"),
    reason="this build registers no trtllm::fp4_block_scale_moe_prerouted",
)
@pytest.mark.parametrize("rank", [0, 7])
def test_the_prerouted_experts_are_bitwise_on_the_spread_tables(rank):
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.kernel_inputs import (
        get_data_or_none,
        to_trtllm_gen_act_type,
    )

    rba = _module("ops.moe.ring_buddy_assign")
    rb = _module("kernels.replicated_experts.ring_buddy")
    rows_list = [16, 41, 64, 96, 128, 192, 256]
    be = _experts(rank, max(rows_list))
    act = int(to_trtllm_gen_act_type(be.activation_type))
    w31_sf = be.w3_w1_weight_scale.view(torch.float8_e4m3fn)
    w2_sf = be.w2_weight_scale.view(torch.float8_e4m3fn)
    zeros = torch.zeros(max(rows_list) * TOP_K, dtype=torch.int32, device="cuda")
    x_sf = torch.tensor([X_SF], dtype=torch.float32, device="cuda")
    for rows in rows_list:
        tile = rb._prerouted_tile(rows)
        config = int(
            torch.ops.trtllm.fp4_block_scale_moe_default_config(
                tile, TOP_K, HIDDEN, INTER, WINDOW, rows, act
            )
        )
        g = torch.Generator(device="cuda").manual_seed(99 + rows)
        x = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=g)
        fp4, sf = torch.ops.trtllm.fp4_quantize(x, x_sf, 16, False, False)
        fp4 = fp4.view(torch.uint8).contiguous()
        sf = sf.reshape(-1).view(torch.float8_e4m3fn).contiguous()
        sel, w = _routing(rows, 9100 + rows)

        def run(lid, wb, meta):
            out = torch.ops.trtllm.fp4_block_scale_moe_prerouted(
                fp4, sf, be.w3_w1_weight, w31_sf, be.w2_weight, w2_sf,
                get_data_or_none(be, "fc31_scale_c"), get_data_or_none(be, "fc31_alpha"),
                get_data_or_none(be, "fc2_alpha"), lid, wb, meta["e2p"], meta["p2t"], meta["c2b"],
                meta["c2m"], meta["nnc"], meta["tnp"], zeros, EXPERTS, TOP_K, INTER, 0, WINDOW, tile,
                config, act,
            )  # fmt: skip
            torch.cuda.synchronize()
            return out[0][:, :HIDDEN]

        la, wa, _, ma = _tables(rba, sel, w, rank, tile, False, True)
        lb, wb, _, mb = _tables(rba, sel, w, rank, tile, True, True)
        ea, eb = ma["e2p"].reshape(-1), mb["e2p"].reshape(-1)
        assert torch.equal(ea >= 0, eb >= 0), (rows, rank)
        slots = torch.nonzero(ea >= 0).flatten()
        rows_a, rows_b = ea[slots].long(), eb[slots].long()
        tnp = int(ma["tnp"][0])
        hot = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ma.items()}
        padded = torch.ones(tnp, dtype=torch.bool, device="cuda")
        padded[rows_a] = False
        assert int(padded.sum()) > 0, (rows, rank)  # the call has padded rows to fill
        hot["p2t"][:tnp][padded] = 0
        stale = run(la, wa, ma)[rows_a].view(torch.int16)
        spread = run(lb, wb, mb)[rows_b].view(torch.int16)
        one_token = run(la, wa, hot)[rows_a].view(torch.int16)
        assert torch.equal(stale, spread), (rows, rank)
        assert torch.equal(stale, one_token), (rows, rank)
