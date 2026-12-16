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
"""TRTLLM-Gen fused MoE refits, padded weight loading and SiTU kernel launches."""

import os
from types import SimpleNamespace

import pytest
import torch
from _torch.moe.moe_test_utils import begin_moe_refit, finalize_moe_refit
from _torch.moe.situ_test_utils import (
    _NVFP4_GROUP_SIZE,
    _TP_HIDDEN,
    _TP_INTERMEDIATE,
    nvfp4_moe_supported,
    situ_supported,
)
from transformers.configuration_utils import PretrainedConfig
from utils.util import getSMVersion

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod, SimpleActivation
from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.quantization import BF16TRTLLMGenFusedMoEMethod
from tensorrt_llm._torch.utils import ActivationType

# Non-gated BF16 layers update kernel-layout slots in place. Gated layers
# reload in creation layout and convert at finalize, preserving the storage
# captured by CUDA graphs.

NUM_EXPERTS = 16
TOP_K = 2
HIDDEN_SIZE = 1024
# TrtllmTrtllmGenBf16Impl.can_implement needs hidden_size and the per-rank
# intermediate size to be multiples of 128 (_SHAPE_ALIGNMENT); create_moe raises
# otherwise because backend degradation is off.
INTERMEDIATE_SIZE = 1024
# Bytes of one expert's projection ([I, H] or [H, I], bf16).
EXPERT_BYTES = INTERMEDIATE_SIZE * HIDDEN_SIZE * 2

requires_trtllm_gen_bf16_moe = pytest.mark.skipif(
    not torch.cuda.is_available() or getSMVersion() not in (100, 103),
    reason="TRTLLM-Gen BF16 MoE requires SM100 or SM103",
)

Weights = dict[str, torch.Tensor]


def _make_module(gated: bool) -> torch.nn.Module:
    pretrained_config = PretrainedConfig()
    pretrained_config.num_experts = NUM_EXPERTS
    pretrained_config.hidden_size = HIDDEN_SIZE
    pretrained_config.moe_intermediate_size = INTERMEDIATE_SIZE
    pretrained_config.intermediate_size = INTERMEDIATE_SIZE
    pretrained_config.torch_dtype = torch.bfloat16
    model_config = ModelConfig(pretrained_config=pretrained_config, moe_backend="TRTLLM")
    kwargs = {} if gated else {"activation": SimpleActivation(kind=ActivationType.Relu2)}
    module = create_moe(
        routing_method=RenormalizeMoeRoutingMethod(top_k=TOP_K),
        reduce_results=True,
        model_config=model_config,
        weight_loading_mode=MoEWeightLoadingMode.VANILLA,
        allow_backend_degradation=False,
        **kwargs,
    )
    module.cuda()
    # The premise of every test: create_moe wraps a TRTLLM-Gen BF16 leaf.
    assert isinstance(module.backend.quant_method, BF16TRTLLMGenFusedMoEMethod)
    return module


def _loaded_module(gated: bool, weights: Weights) -> torch.nn.Module:
    module = _make_module(gated)
    module.load_weights([dict(weights)])
    module.post_load_weights()
    return module


def _refit(
    module: torch.nn.Module, buckets: list[Weights], storage: tuple[int, int] | None = None
) -> None:
    """The engine's begin walk, one partial load per bucket, then its finalize walk.

    With ``storage``, also assert that the refit stays in place: the
    kernel-layout tensors are still registered after the begin walk and after
    finalize.
    """
    begin_moe_refit(module)
    if storage is not None:
        _assert_kept_in_kernel_layout(module, storage)
    for bucket in buckets:
        module.load_weights([dict(bucket)], allow_partial_loading=True)
    finalize_moe_refit(module)
    if storage is not None:
        _assert_kept_in_kernel_layout(module, storage)


def _expert_weights(gated: bool, seed: int) -> Weights:
    """VANILLA per-expert weights: w1/w3 [I, H], w2 [H, I]. A non-gated layer
    gets the empty w3 the Nemotron-H weight mapper passes."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, device="cuda").to(torch.bfloat16)

    weights: Weights = {}
    for e in range(NUM_EXPERTS):
        w1 = rand(INTERMEDIATE_SIZE, HIDDEN_SIZE)
        weights[f"{e}.w1.weight"] = w1
        weights[f"{e}.w3.weight"] = rand(INTERMEDIATE_SIZE, HIDDEN_SIZE) if gated else w1[:0]
        weights[f"{e}.w2.weight"] = rand(HIDDEN_SIZE, INTERMEDIATE_SIZE)
    return weights


def _pick(weights: Weights, experts: set[int], leaves: set[str]) -> Weights:
    return {
        k: v
        for k, v in weights.items()
        if int(k.split(".")[0]) in experts and k.split(".")[1] in leaves
    }


def _buckets(weights: Weights, order: str) -> list[Weights]:
    everyone = set(range(NUM_EXPERTS))
    low, high = set(range(NUM_EXPERTS // 2)), set(range(NUM_EXPERTS // 2, NUM_EXPERTS))
    return {
        "fc1_then_fc2": [_pick(weights, everyone, {"w1", "w3"}), _pick(weights, everyone, {"w2"})],
        "fc2_then_fc1": [_pick(weights, everyone, {"w2"}), _pick(weights, everyone, {"w1", "w3"})],
        "single_bucket": [weights],
        # fc1 and fc2 of one expert in different buckets, plus an empty bucket.
        "split_experts": [
            _pick(weights, high, {"w1", "w3"}),
            {},
            _pick(weights, low, {"w1", "w3"}) | _pick(weights, high, {"w2"}),
            _pick(weights, low, {"w2"}),
        ],
        # w1 and w3 of one expert in different buckets.
        "split_gate_up": [
            _pick(weights, everyone, {"w1"}),
            _pick(weights, everyone, {"w3"}),
            _pick(weights, everyone, {"w2"}),
        ],
    }[order]


def _snapshot(module: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    backend = module.backend
    return backend.w3_w1_weight.data.clone(), backend.w2_weight.data.clone()


def _storage(module: torch.nn.Module) -> tuple[int, int]:
    backend = module.backend
    return backend.w3_w1_weight.data_ptr(), backend.w2_weight.data_ptr()


def _fresh_load(gated: bool, weights: Weights) -> tuple[torch.Tensor, torch.Tensor]:
    module = _loaded_module(gated, weights)
    torch.cuda.synchronize()
    return _snapshot(module)


def _assert_matches(
    module: torch.nn.Module, expected: tuple[torch.Tensor, torch.Tensor], label: str
) -> None:
    for name, got, want in zip(("w3_w1_weight", "w2_weight"), _snapshot(module), expected):
        assert torch.equal(got, want), f"{label}: {name} after refit differs from a fresh load"


def _assert_kept_in_kernel_layout(module: torch.nn.Module, storage: tuple[int, int]) -> None:
    backend = module.backend
    assert backend.w3_w1_weight.dim() == 4 and backend.w2_weight.dim() == 4, (
        "a non-gated layer must keep its kernel-layout experts during a refit"
    )
    assert _storage(module) == storage, (
        "the kernel-layout storage must survive the refit (CUDA graphs captured it)"
    )


def _refit_peak(
    module: torch.nn.Module, buckets: list[Weights], storage: tuple[int, int] | None = None
) -> int:
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _refit(module, buckets, storage)
    return torch.cuda.max_memory_allocated() - base


@requires_trtllm_gen_bf16_moe
@pytest.mark.parametrize(
    "order", ["fc1_then_fc2", "fc2_then_fc1", "single_bucket", "split_experts", "split_gate_up"]
)
def test_inplace_refit_matches_fresh_load(order: str) -> None:
    initial, update = _expert_weights(False, seed=1), _expert_weights(False, seed=2)
    expected = _fresh_load(False, update)

    module = _loaded_module(False, initial)
    storage = _storage(module)
    begin_moe_refit(module)
    _assert_kept_in_kernel_layout(module, storage)
    for bucket in _buckets(update, order):
        module.load_weights([dict(bucket)], allow_partial_loading=True)
    finalize_moe_refit(module)
    _assert_matches(module, expected, order)
    _assert_kept_in_kernel_layout(module, storage)


@requires_trtllm_gen_bf16_moe
def test_repeated_inplace_refit_stays_in_place() -> None:
    """Every sync of an RL run takes the in-place path, not only the first."""
    module = _loaded_module(False, _expert_weights(False, seed=1))
    storage = _storage(module)
    for seed in (2, 3):
        update = _expert_weights(False, seed=seed)
        peak = _refit_peak(module, _buckets(update, "split_experts"), storage)
        # A few expert-sized temporaries, never a second copy of the layer.
        assert peak <= 4 * EXPERT_BYTES, f"refit seed {seed}: peak {peak} B"
        _assert_matches(module, _fresh_load(False, update), f"refit seed {seed}")


@requires_trtllm_gen_bf16_moe
@pytest.mark.parametrize("delivered", ["half_the_experts", "w2_only"])
def test_undelivered_experts_keep_their_weights(delivered: str) -> None:
    initial, update = _expert_weights(False, seed=1), _expert_weights(False, seed=2)
    everyone, low = set(range(NUM_EXPERTS)), set(range(NUM_EXPERTS // 2))
    if delivered == "half_the_experts":
        bucket = _pick(update, low, {"w1", "w3", "w2"})
        mixed = {k: (update if int(k.split(".")[0]) in low else initial)[k] for k in initial}
    else:
        bucket = _pick(update, everyone, {"w2"})
        mixed = {k: (update if k.split(".")[1] == "w2" else initial)[k] for k in initial}

    module = _loaded_module(False, initial)
    _refit(module, [bucket], _storage(module))
    _assert_matches(module, _fresh_load(False, mixed), delivered)


@requires_trtllm_gen_bf16_moe
def test_untouched_layer_keeps_its_weights() -> None:
    """A layer no bucket touches: only the pre_reload and finalize walks run."""
    initial = _expert_weights(False, seed=1)
    module = _loaded_module(False, initial)
    _refit(module, [], _storage(module))
    _assert_matches(module, _fresh_load(False, initial), "untouched")


@requires_trtllm_gen_bf16_moe
@pytest.mark.parametrize("gated", [False, True], ids=["relu2", "swiglu"])
def test_repeated_finalize_is_a_no_op(gated: bool) -> None:
    """A layer already in the kernel layout is not converted again."""
    module = _loaded_module(gated, _expert_weights(gated, seed=1))
    storage, before = _storage(module), _snapshot(module)
    finalize_moe_refit(module)
    _assert_kept_in_kernel_layout(module, storage)
    _assert_matches(module, before, "second finalize")


@requires_trtllm_gen_bf16_moe
def test_reload_before_the_first_finalize_loads_in_the_creation_layout() -> None:
    """A layer not converted yet has nothing to update in place: the reload
    writes its creation-layout tensors and finalize converts them."""
    update = _expert_weights(False, seed=2)
    module = _make_module(False)
    begin_moe_refit(module)
    assert module.backend.w3_w1_weight.dim() == 3, "nothing to keep before the first finalize"
    module.load_weights([dict(update)])
    finalize_moe_refit(module)
    _assert_matches(module, _fresh_load(False, update), "reload before the first finalize")


@requires_trtllm_gen_bf16_moe
@pytest.mark.parametrize("projection", ["w3_w1", "w2"])
def test_missing_expert_fails_a_non_partial_load(projection: str) -> None:
    module = _loaded_module(False, _expert_weights(False, seed=1))
    begin_moe_refit(module)
    leaves = {"w1", "w3"} if projection == "w3_w1" else {"w2"}
    update = _expert_weights(False, seed=2)
    bucket = {
        k: v
        for k, v in update.items()
        if not (k.split(".")[0] == "0" and k.split(".")[1] in leaves)
    }
    with pytest.raises(ValueError, match="allow_partial_loading is not set"):
        module.load_weights([bucket])


@requires_trtllm_gen_bf16_moe
@pytest.mark.parametrize("order", ["split_experts", "split_gate_up"])
def test_gated_layer_takes_the_re_creating_path(order: str) -> None:
    """w3 and w1 rows of one expert are interleaved, and a bucket may carry only
    one of them, so a gated layer re-creates and converts at finalize."""
    initial, update = _expert_weights(True, seed=1), _expert_weights(True, seed=2)
    module = _loaded_module(True, initial)
    storage = _storage(module)
    begin_moe_refit(module)
    assert module.backend.w3_w1_weight.dim() == 3, "a gated layer must take the re-creating path"
    for bucket in _buckets(update, order):
        module.load_weights([dict(bucket)], allow_partial_loading=True)
    finalize_moe_refit(module)
    _assert_matches(module, _fresh_load(True, update), f"gated {order}")
    assert module.backend.w3_w1_weight.dim() == 4 and _storage(module) == storage, (
        "the re-creating path must copy back into the storage CUDA graphs captured"
    )


@requires_trtllm_gen_bf16_moe
def test_gated_layer_in_kernel_layout_refuses_a_split_gate_up_load() -> None:
    """Without pre_reload_weights a gated layer stays in the kernel layout, where
    one half of an expert cannot be written alone."""
    module = _loaded_module(True, _expert_weights(True, seed=1))
    w1_only = _buckets(_expert_weights(True, seed=2), "split_gate_up")[0]
    with pytest.raises(ValueError, match="needs w1 and w3 of an expert in one load"):
        module.load_weights([dict(w1_only)], allow_partial_loading=True)


# EPLB host copies must match the shuffled BlockMajorK device slots.
_LAUNCH_EVIDENCE_SCRIPTS = {
    # MXFP4: the K3 fused block (MXFP8 activations x group-32 MXFP4 weights).
    "mxfp4": r"""
import torch
from _torch.moe.situ_test_utils import _K3Config, _make_block_pair

device = torch.device("cuda")
config = _K3Config()
fused, _ = _make_block_pair(config, device)
x = torch.randn(1, 16, config.hidden_size, dtype=torch.bfloat16, device=device) * 0.5
fused(x)
torch.cuda.synchronize()
assert fused._cubin_call_count == 1
""",
    # NVFP4: the routed MoE on the TRTLLM-Gen backend (group-16 scales).
    "nvfp4": r"""
import torch
from _torch.moe.situ_test_utils import (
    _TP_EXPERTS,
    _TP_HIDDEN,
    _TP_INTERMEDIATE,
    _load_nvfp4_bank_for,
    _make_nvfp4_expert_bank,
    _make_nvfp4_moe,
    _make_test_gate,
)

gate = _make_test_gate()
moe = _make_nvfp4_moe(gate, moe_backend="TRTLLM")
bank = _make_nvfp4_expert_bank(_TP_EXPERTS, _TP_INTERMEDIATE, _TP_HIDDEN)
_load_nvfp4_bank_for(moe, bank, "TRTLLM")

torch.manual_seed(5)
x = torch.randn(16, _TP_HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.5
out = moe.forward(x, gate.compute_logits(x), all_rank_num_tokens=None)
torch.cuda.synchronize()
assert torch.isfinite(out).all()
""",
}


_SITU_CUBIN_FAMILY = {"mxfp4": "MxE4m3_MxE2m1", "nvfp4": "E2m1_E2m1E2m1"}


@situ_supported
@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_fused_forward_launches_situ_kernel(fmt):
    """Launch evidence: the FC1 kernel selected must be a siTuGlu cubin from
    the expected quantization family.

    ``siTuGlu`` alone only proves that *some* SiTu kernel ran. The family
    substring is what separates the MXFP4 drop from the NVFP4 one, so a path
    silently resolving to the other family still fails here.

    Runs in a subprocess because the C++ logger level is fixed at process
    start (TLLM_LOG_LEVEL) and TLLM_BATCHED_GEMM_PRINT_NAME logs at INFO.
    """
    import subprocess
    import sys

    env = dict(os.environ)
    env["TLLM_BATCHED_GEMM_PRINT_NAME"] = "1"
    env["TLLM_LOG_LEVEL"] = "INFO"
    this_dir = os.path.dirname(os.path.abspath(__file__))
    # The child process imports ``_torch.moe.models.kimi_k3.ref``, so the root it
    # needs on PYTHONPATH is tests/unittest, not the repo's tests/ directory.
    unittest_root = os.path.abspath(os.path.join(this_dir, "..", "..", "..", ".."))
    env["PYTHONPATH"] = os.pathsep.join([this_dir, unittest_root, env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, "-c", _LAUNCH_EVIDENCE_SCRIPTS[fmt]],
        capture_output=True,
        text=True,
        env=env,
        cwd=this_dir,
        timeout=600,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, f"fused forward failed:\n{log[-4000:]}"
    assert "siTuGlu" in log, (
        "expected the FC1 launch log to name a siTuGlu kernel; got:\n" + log[-4000:]
    )
    family = _SITU_CUBIN_FAMILY[fmt]
    assert family.lower() in log.lower(), (
        f"expected a {fmt.upper()} ({family}) SiTu cubin; got:\n" + log[-4000:]
    )


@nvfp4_moe_supported
def test_tp16_nvfp4_padded_loaders_preserve_rank_ownership():
    """All four NVFP4 loaders slice rank 15 before adding a zero tail."""
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4TRTLLMGenFusedMoEMethod

    method = object.__new__(NVFP4TRTLLMGenFusedMoEMethod)
    method.weight_alignment, method.input_hidden_alignment = method.resolve_alignments(
        _TP_HIDDEN, _TP_INTERMEDIATE // 16
    )
    module = SimpleNamespace(
        intermediate_size=_TP_INTERMEDIATE,
        intermediate_size_per_partition=_TP_INTERMEDIATE // 16,
        is_gated_activation=True,
        scaling_vector_size=_NVFP4_GROUP_SIZE,
        tp_size=16,
        tp_rank=15,
    )
    device = torch.device("cuda")

    # Use periods coprime to the shard widths so that each rank has distinct data.
    w1 = (
        torch.arange(_TP_INTERMEDIATE * 2, dtype=torch.int64)
        .reshape(_TP_INTERMEDIATE, 2)
        .remainder(251)
        .to(torch.uint8)
    )
    w3 = (w1 + 37).to(torch.uint8)
    w3_w1_dst = torch.full((512, 2), 0xFF, dtype=torch.uint8, device=device)
    method.load_expert_w3_w1_weight(module, w1, w3, w3_w1_dst)
    w3_dst, w1_dst = w3_w1_dst.chunk(2, dim=0)
    assert torch.equal(w3_dst[:192].cpu(), w3[-192:])
    assert torch.equal(w1_dst[:192].cpu(), w1[-192:])
    assert torch.count_nonzero(w3_dst[192:]) == 0
    assert torch.count_nonzero(w1_dst[192:]) == 0

    w2 = (
        torch.arange(2 * (_TP_INTERMEDIATE // 2), dtype=torch.int64)
        .reshape(2, _TP_INTERMEDIATE // 2)
        .remainder(251)
        .to(torch.uint8)
    )
    w2_dst = torch.full((2, 128), 0xFF, dtype=torch.uint8, device=device)
    method.load_expert_w2_weight(module, w2, w2_dst)
    assert torch.equal(w2_dst[:, :96].cpu(), w2[:, -96:])
    assert torch.count_nonzero(w2_dst[:, 96:]) == 0

    w1_sf = (
        torch.arange(_TP_INTERMEDIATE * 2, dtype=torch.float32)
        .reshape(_TP_INTERMEDIATE, 2)
        .remainder(17)
        .div(8)
        .to(torch.float8_e4m3fn)
    )
    w3_sf = (w1_sf.float() + 0.25).to(torch.float8_e4m3fn)
    w3_w1_sf_dst = torch.full((512, 2), 1.0, dtype=torch.float8_e4m3fn, device=device)
    method.load_expert_w3_w1_weight_scale_nvfp4(module, w1_sf, w3_sf, w3_w1_sf_dst)
    w3_sf_dst, w1_sf_dst = w3_w1_sf_dst.chunk(2, dim=0)
    assert torch.equal(w3_sf_dst[:192].float().cpu(), w3_sf[-192:].float())
    assert torch.equal(w1_sf_dst[:192].float().cpu(), w1_sf[-192:].float())
    assert torch.count_nonzero(w3_sf_dst[192:].float()) == 0
    assert torch.count_nonzero(w1_sf_dst[192:].float()) == 0

    w2_sf = (
        torch.arange(2 * (_TP_INTERMEDIATE // _NVFP4_GROUP_SIZE), dtype=torch.float32)
        .reshape(2, _TP_INTERMEDIATE // _NVFP4_GROUP_SIZE)
        .remainder(17)
        .div(8)
        .to(torch.float8_e4m3fn)
    )
    w2_sf_dst = torch.full((2, 16), 1.0, dtype=torch.float8_e4m3fn, device=device)
    method.load_expert_w2_weight_scale_nvfp4(module, w2_sf, w2_sf_dst)
    assert torch.equal(w2_sf_dst[:, :12].float().cpu(), w2_sf[:, -12:].float())
    assert torch.count_nonzero(w2_sf_dst[:, 12:].float()) == 0
