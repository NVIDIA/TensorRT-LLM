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
"""Partial (bucketed) weight loading, the property an RL refit relies on, without an engine.

An RL refit (``WorkerExtension.update_weights``) streams a checkpoint into a running model in
buckets: the weight mapper's update session opens, the model's ``pre_reload_weights`` hooks run,
one ``load_weights(..., allow_partial_loading=True)`` per bucket, then the session closes and the
post-load hooks run. The bucketing is arbitrary, so a weight can arrive without its scale and a
fused QKV or gate/up projection can see one shard at a time. A model supports refit when that
sequence leaves it bitwise where a single-shot load of the same checkpoint does.

Per model, over a tiny model built from the real model class and the real HF weight mapper:

* Qwen3 and Qwen3Moe: BF16, FP8 block scales and NVFP4.
* Qwen3.5 (GDN and full attention, MoE): BF16, FP8 block scales, MXFP8 and NVFP4. MXFP8 and NVFP4
  quantize the attention, the GDN output projection, the shared expert and the routed experts;
  the GDN input projections stay BF16.
* Nemotron-H (Mamba2, latent MoE, attention): BF16, per-tensor FP8 and NVFP4, and the Mamba2
  state it derives from its weights.

One more set checks the session lifecycle on tiny models: begin, finish, abort, and the prefix
cache reset.

A model's checkpoint comes from the HF model of the same architecture (``hf_checkpoint``), so
names and shapes follow the HF implementation, then goes through the quantizer its precision
needs. Every model starts as an engine started with ``load_format="dummy"`` is before its first
refit (dummy weights, post-load hooks run), and every refit runs ``WorkerExtension.update_weights``
over a mocked engine and a real ``ModelLoader``. The end-to-end tests check agreement with the HF
reference for Qwen3 in BF16 and for the routed experts of Qwen3.5 in MXFP8.
"""

import re
import zlib
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple, cast
from unittest.mock import MagicMock, patch

import pytest
import torch
from _torch.helpers import per_block_cast_to_fp8
from test_common.moe_tactics import fp8_block_scales_moe_tactic, skip_unless_moe_tactic_runs_here
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    NemotronHConfig,
    PretrainedConfig,
    Qwen3_5MoeTextConfig,
    Qwen3Config,
    Qwen3MoeConfig,
    Qwen3NextConfig,
)
from transformers import Qwen3_5MoeForCausalLM as HFQwen3_5MoeForCausalLM
from utils.util import skip_pre_blackwell, skip_pre_hopper

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints import model_hooks
from tensorrt_llm._torch.models.checkpoints.auto_mapper import AutoCheckpointMapper
from tensorrt_llm._torch.models.checkpoints.hf.qwen3_5_weight_mapper import Qwen3_5MoeHfWeightMapper
from tensorrt_llm._torch.models.modeling_nemotron_h import NemotronHForCausalLM
from tensorrt_llm._torch.models.modeling_qwen3 import Qwen3ForCausalLM
from tensorrt_llm._torch.models.modeling_qwen3_5 import (
    Qwen3_5MoeForCausalLM,
    Qwen35ConfigCompat,
    _Qwen3_5VLModel,
)
from tensorrt_llm._torch.models.modeling_qwen3_moe import Qwen3MoeForCausalLM
from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VisionModelBase
from tensorrt_llm._torch.modules.mxfp8_utils import quant_bf16_to_mxfp8
from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader, initialize_dummy_weights
from tensorrt_llm._torch.utils import get_device_uuid
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.llmapi.rlhf_utils import WorkerExtension
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

# Named tensors: a checkpoint, a bucket of one, or the state of a model.
Weights = dict[str, torch.Tensor]
# Builds a fresh ``(model, mapper)``.
ModelFactory = Callable[[], tuple[nn.Module, Any]]


def requires_hopper(test: Callable[..., Any]) -> Callable[..., Any]:
    return requires_cuda(skip_pre_hopper(test))


# ---------------------------------------------------------------------------------------------
# Shared: checkpoints, quantizers, the refit sequence and its two checks
# ---------------------------------------------------------------------------------------------


def bits(tensor: torch.Tensor) -> torch.Tensor:
    """Bit pattern: 0x7F and 0xFF are NaN in float8_e4m3fn, so ``torch.equal`` on the value
    would call identical buffers different."""
    return tensor.detach().flatten().contiguous().view(torch.uint8)


class TensorState(NamedTuple):
    """A tensor as the comparison sees it: its layout and its bytes. The bytes alone would call a
    packed weight reshaped from ``[2, 3, 4]`` to ``[2, 4, 3]`` unchanged."""

    shape: torch.Size
    dtype: torch.dtype
    bits: torch.Tensor


def tensor_state(tensor: torch.Tensor) -> TensorState:
    return TensorState(tensor.shape, tensor.dtype, bits(tensor))


def model_state(model: torch.nn.Module) -> dict[str, TensorState]:
    """Every parameter and buffer, the non-persistent derived buffers included."""
    return {
        **{name: tensor_state(p) for name, p in model.named_parameters()},
        **{name: tensor_state(b) for name, b in model.named_buffers()},
    }


def assert_same_state(model: nn.Module, expected: dict[str, TensorState], label: str) -> None:
    actual = model_state(model)
    assert actual.keys() == expected.keys(), label
    differing = [
        name
        for name in expected
        if actual[name].shape != expected[name].shape
        or actual[name].dtype != expected[name].dtype
        or not torch.equal(actual[name].bits, expected[name].bits)
    ]
    assert not differing, f"{label}: differs from the single-shot load in {differing}"


class _Session:
    """A ``WorkerExtension`` over ``model``, with the engine around it mocked: the model loader is
    real, so ``update_weights`` runs ``ModelLoader.reload`` and the mapper's update session."""

    def __init__(self, model: nn.Module, mapper: Any) -> None:
        self.model = model
        # Any: the update-session methods are replaced by mocks below.
        self.loader: Any = ModelLoader.__new__(ModelLoader)
        self.loader.weight_mapper = mapper
        self.loader._weight_load_num_threads = None
        for name in ("begin_update_weights", "finalize_update_weights", "abort_update_weights"):
            setattr(self.loader, name, MagicMock(wraps=getattr(self.loader, name)))
        self.engine = MagicMock()
        # The order in which a session invalidates the encoder cache, loads and finalizes.
        order = MagicMock()
        order.attach_mock(self.engine.invalidate_multimodal_encoder_cache, "invalidate")
        order.attach_mock(MagicMock(wraps=self.loader.reload), "reload")
        order.attach_mock(self.loader.finalize_update_weights, "finalize")
        self.loader.reload = order.reload
        self._order = order
        self.engine.model_engine = SimpleNamespace(
            model=self.model,
            model_loader=self.loader,
            unwrap_compiled_model_for_refit=MagicMock(),
            restore_compiled_model_after_refit=MagicMock(),
        )
        # Any: the worker sets engine and device_id on itself when it starts.
        extension = cast(Any, WorkerExtension.__new__(WorkerExtension))
        extension.engine = self.engine
        extension.device_id = torch.cuda.current_device()
        self.extension = extension

    def handles(self, bucket: dict[str, torch.Tensor]) -> dict:
        """What the trainer sends: per device, ``(name, (rebuild_fn, args))``."""
        return {
            get_device_uuid(self.extension.device_id): [
                (name, (lambda *_args, tensor=tensor: tensor, (None,) * 7))
                for name, tensor in bucket.items()
            ]
        }

    def update(self, buckets: list[dict[str, torch.Tensor]]) -> None:
        """One full session: a call per bucket, then the finishing call. The finishing call
        collects garbage to return memory to the driver, which a tiny model does not need."""
        with patch("gc.collect", lambda *args, **kwargs: 0):
            for bucket in buckets:
                self.extension.update_weights(self.handles(bucket))
            self.extension.update_weights(None)

    @property
    def call_order(self) -> list[str]:
        return [call[0] for call in self._order.mock_calls]

    @property
    def in_session(self) -> bool:
        return hasattr(self.model, "first_pre_reload_weights")


def refit(model: nn.Module, mapper: Any, buckets: list[dict[str, torch.Tensor]]) -> None:
    """One refit as an engine runs it: ``WorkerExtension.update_weights`` over ``model``, once per
    bucket and once to finish, through ``ModelLoader.reload`` and the mapper's update session."""
    _Session(model, mapper).update(buckets)


def collapse_layer_index(name: str) -> str:
    """``layers.3.mixer.experts.7.up_proj`` becomes ``layers.*.mixer.experts.7.up_proj``."""
    return re.sub(r"(\.layers\.)\d+\.", r"\1*.", name)


def buckets_by_kind(checkpoint: Weights, reverse: bool = False) -> list[Weights]:
    """One bucket per weight kind: the layer index is collapsed, every expert projection is a
    bucket of its own, and a weight and its scale are separate buckets."""
    groups = sorted({collapse_layer_index(name) for name in checkpoint}, reverse=reverse)
    return [
        {name: tensor for name, tensor in checkpoint.items() if collapse_layer_index(name) == group}
        for group in groups
    ]


# ---------------------------------------------------------------------------------------------
# Checkpoints. A model's test builds its checkpoint from the HF model of the same architecture,
# so names and shapes come from the HF implementation rather than from the test. A model whose
# checkpoint cannot be had that way passes its own builder instead.
# ---------------------------------------------------------------------------------------------


def hf_checkpoint(
    hf_config: PretrainedConfig,
    model_cls: type[nn.Module] | None = None,
    *,
    seed: int = 0,
    rename: Callable[[str], str | None] | None = None,
) -> Weights:
    """The BF16 ``state_dict`` of a randomly initialized HF model, on the GPU.

    ``model_cls`` defaults to ``AutoModelForCausalLM``. ``rename`` maps an HF name to the name
    the checkpoint carries on disk, or to ``None`` to leave the weight out.
    """
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        if model_cls is None:
            model = AutoModelForCausalLM.from_config(hf_config, dtype=torch.bfloat16)
        else:
            model = model_cls(hf_config).to(torch.bfloat16)
    renamed = {}
    for name, tensor in model.state_dict().items():
        name = rename(name) if rename else name
        if name is not None:
            renamed[name] = tensor.detach().to("cuda")
    return renamed


def per_expert(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Split the fused 3D expert tensors of an HF state dict into ``experts.N.<proj>.weight``,
    the layout a quantized checkpoint, and a refit, carries."""
    out = {}
    for name, tensor in state.items():
        if tensor.ndim == 3 and name.endswith("experts.gate_up_proj"):
            prefix = name.removesuffix("gate_up_proj")
            for e, fused in enumerate(tensor):
                gate, up = fused.chunk(2, dim=0)
                out[f"{prefix}{e}.gate_proj.weight"] = gate.contiguous()
                out[f"{prefix}{e}.up_proj.weight"] = up.contiguous()
        elif tensor.ndim == 3 and name.endswith(("experts.up_proj", "experts.down_proj")):
            prefix, proj = name.rsplit(".", 1)
            for e, weight in enumerate(tensor):
                out[f"{prefix}.{e}.{proj}.weight"] = weight.contiguous()
        else:
            out[name] = tensor
    return out


def _quantize_matching(
    state: Weights, pattern: re.Pattern, quantize: Callable[[str, torch.Tensor], Weights]
) -> Weights:
    out = {}
    for name, tensor in state.items():
        if pattern.search(name):
            out.update(quantize(name, tensor))
        else:
            out[name] = tensor
    return out


def quantize_fp8_block(state: Weights, pattern: re.Pattern) -> Weights:
    """``weight`` and ``weight_scale_inv`` for every tensor whose name matches ``pattern``."""

    def quantize(name: str, tensor: torch.Tensor) -> Weights:
        weight, scale = per_block_cast_to_fp8(tensor)
        return {name: weight, name.replace(".weight", ".weight_scale_inv"): scale}

    return _quantize_matching(state, pattern, quantize)


def quantize_fp8_per_tensor(state: Weights, pattern: re.Pattern) -> Weights:
    """``weight`` with a scalar ``weight_scale`` and ``input_scale`` for every tensor matching
    ``pattern``: the per-tensor FP8 layout of a ModelOpt checkpoint. The input scales differ from
    tensor to tensor, so that the maximum a fused projection takes over its shards depends on
    which shards arrived."""

    def quantize(name: str, tensor: torch.Tensor) -> Weights:
        scale = (tensor.float().abs().amax() / 448.0).clamp(min=1e-12)
        generator = torch.Generator().manual_seed(zlib.crc32(name.encode()))
        input_scale = 0.5 + torch.rand((), generator=generator)
        return {
            name: (tensor.float() / scale).to(torch.float8_e4m3fn),
            name.replace(".weight", ".weight_scale"): scale,
            name.replace(".weight", ".input_scale"): input_scale.to(scale),
        }

    return _quantize_matching(state, pattern, quantize)


def quantize_mxfp8(state: Weights, pattern: re.Pattern, block_size: int = 32) -> Weights:
    """``weight`` and UE8M0 ``weight_scale_inv`` for every tensor matching ``pattern``."""

    def quantize(name: str, tensor: torch.Tensor) -> Weights:
        weight, scale = quant_bf16_to_mxfp8(tensor, block_size)
        return {name: weight, name.replace(".weight", ".weight_scale_inv"): scale}

    return _quantize_matching(state, pattern, quantize)


def quantize_nvfp4(
    state: Weights, pattern: re.Pattern, fused_group: re.Pattern, block_size: int = 16
) -> Weights:
    """``weight`` / ``weight_scale`` / ``weight_scale_2`` for every tensor matching ``pattern``.

    Tensors the model fuses (q/k/v, gate/up) share one ``weight_scale_2``: ``fused_group`` has
    one capture group, the name with the projection removed, equal across a fused set.
    """
    scale_2 = {}
    for name, tensor in state.items():
        if pattern.search(name):
            group = fused_group.sub(r"\1", name)
            amax = tensor.float().abs().amax() / (6.0 * 448.0)
            scale_2[group] = torch.maximum(scale_2.get(group, amax), amax)

    def quantize(name: str, tensor: torch.Tensor) -> Weights:
        s2 = scale_2[fused_group.sub(r"\1", name)]
        packed, block_scale = torch.ops.trtllm.fp4_quantize(
            tensor, s2.reciprocal(), block_size, False, False
        )
        return {
            name: packed.to(torch.uint8),
            name + "_scale": block_scale.view(torch.float8_e4m3fn).reshape(
                tensor.shape[0], tensor.shape[1] // block_size
            ),
            name + "_scale_2": s2,
        }

    return _quantize_matching(state, pattern, quantize)


# ---------------------------------------------------------------------------------------------
# The two checks every model runs.
# ---------------------------------------------------------------------------------------------


def bind_mapper(model: nn.Module, model_config: ModelConfig, mapper: Any) -> tuple[nn.Module, Any]:
    """Attach the mapper a refit hands to ``load_weights``, and bring the model to the state of an
    engine started with ``load_format="dummy"`` before its first refit: dummy weights, post-load
    hooks run. A weight a refit does not deliver then stays at its dummy value, and every refit
    takes the path of a model that was loaded before. ``make_model`` callables end with this.

    Everything is zeroed first. Dummy initialization leaves the calibration scalars and the integer
    buffers alone, and a fresh module holds uninitialized memory in some of them, which would make
    two models differ without any refit."""
    mapper.init_model_and_config(model, model_config)
    for tensor in [*model.parameters(), *model.buffers()]:
        tensor.data.zero_()
    initialize_dummy_weights(model)
    model_hooks.walk_full_post_load(model)
    return model, mapper


def moe_kwargs(moe_tactic: str | None, quant_config: QuantConfig, architecture: str) -> dict:
    """``ModelConfig`` arguments that pin the MoE implementations ``moe_tactic`` names, and the
    ``moe_backend`` literal the model is built for. A tactic runs nothing else: a layer no named
    implementation serves fails to build."""
    if moe_tactic is None:
        return {}
    return dict(
        moe_tactic=moe_tactic,
        moe_backend=ModelConfig.pinned_moe_backend(
            moe_tactic, quant_config, architecture=architecture
        ),
    )


# The MoE implementations each precision's experts run on, one ``moe_config.tactic`` pins each. A
# tactic that names no implementation of the experts' format fails to build, so a combination
# listed here is one that builds on SM100 (checked there): CUTLASS has no FP8 block-scale kernel,
# TRTLLM-Gen and CuteDSL have no MXFP8 or per-tensor FP8 one, CuteDSL has no BF16 one for these
# layers. ``trtllm_gen``, ``cutedsl`` and ``deepgemm`` run on the SM100 family only.
MOE_TACTICS = {
    "bf16": ["cutlass", "trtllm_gen"],
    "fp8": ["cutlass"],
    "fp8_block_scales": ["trtllm_gen", "deepgemm.grouped_gemm"],
    "mxfp8": ["cutlass"],
    "nvfp4": ["cutlass", "trtllm_gen", "cutedsl.grouped_gemm"],
}


# Precisions whose kernels run on Blackwell only; BF16, FP8 and FP8 block scales run on Hopper too.
BLACKWELL_ONLY_PRECISIONS = ("mxfp8", "nvfp4")


def default_moe_tactic(precision: str) -> str | None:
    """The tactic a model built without one runs: CUTLASS, or for FP8 block scales, which it does
    not name, DeepGEMM where that runs (see ``fp8_block_scales_moe_tactic``) and AUTO elsewhere."""
    return fp8_block_scales_moe_tactic() if precision == "fp8_block_scales" else "cutlass"


def moe_tactic_cases(precisions: list[str], *, exclude_tactic: str | None = None) -> list:
    """``(precision, moe_tactic)`` cases of ``MOE_TACTICS``, built without asking the GPU so every
    machine collects the same node ids; MXFP8 and NVFP4 ones Blackwell-only. A test passes its case
    to ``skip_unless_new_moe_tactic_runs_here``."""
    return [
        pytest.param(
            precision,
            tactic,
            marks=skip_pre_blackwell if precision in BLACKWELL_ONLY_PRECISIONS else (),
            id=f"{precision}-{tactic.split('.')[0]}",
        )
        for precision in precisions
        for tactic in MOE_TACTICS[precision]
        if tactic != exclude_tactic
    ]


def skip_unless_new_moe_tactic_runs_here(precision: str, moe_tactic: str) -> None:
    """Skip the model's default tactic, which its plain refit test runs, and a tactic this GPU
    does not run."""
    if moe_tactic == default_moe_tactic(precision):
        pytest.skip(f"{moe_tactic} is the default tactic of {precision}; the plain test runs it")
    skip_unless_moe_tactic_runs_here(moe_tactic)


def check_bucketed_refit(
    make_model: ModelFactory, checkpoint: Weights, reverse_orders: tuple[bool, ...]
) -> None:
    """Compare each bucket order on a fresh model against one single-shot reference."""
    reference, reference_mapper = make_model()
    refit(reference, reference_mapper, [dict(checkpoint)])
    expected = model_state(reference)
    assert any(torch.count_nonzero(t.bits) for t in expected.values())
    del reference, reference_mapper

    for reverse in reverse_orders:
        model, mapper = make_model()
        refit(model, mapper, buckets_by_kind(checkpoint, reverse))
        assert_same_state(model, expected, f"per-weight-kind buckets (reverse={reverse})")
        del model, mapper


def check_undelivered_weight_detected(
    make_model: ModelFactory, checkpoint: Weights, lost: str | Callable[[str], bool]
) -> None:
    """The comparison above must fail if a bucket is lost, or it proves nothing. ``lost`` is a
    name suffix, or a predicate, selecting the one bucket to drop."""
    reference, reference_mapper = make_model()
    refit(reference, reference_mapper, [dict(checkpoint)])
    expected = model_state(reference)
    del reference

    selects = lost if callable(lost) else (lambda name: name.endswith(lost))
    buckets = buckets_by_kind(checkpoint)
    dropped = [b for b in buckets if any(selects(n) for n in b)]
    assert len(dropped) == 1
    model, mapper = make_model()
    refit(model, mapper, [b for b in buckets if b is not dropped[0]])
    with pytest.raises(AssertionError, match="differs from the single-shot load"):
        assert_same_state(model, expected, "bucket dropped")


# ---------------------------------------------------------------------------------------------
# Qwen3 and Qwen3Moe
# ---------------------------------------------------------------------------------------------


HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 256
QWEN3_NUM_EXPERTS = 4
NVFP4_BLOCK_SIZE = 16
# Quantized weights get a ``weight_scale_inv`` next to them in the checkpoint.
_QUANTIZED_WEIGHT = re.compile(
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$"
)
# Same fusion group: q/k/v of one layer, gate/up of one layer or expert.
_FUSED_GROUP = re.compile(r"(.*)(?:q_proj|k_proj|v_proj|gate_proj|up_proj)\.weight$")


def _qwen3_config(moe: bool) -> PretrainedConfig:
    kwargs = dict(
        vocab_size=128,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=32,
        rope_scaling=None,
        attention_bias=False,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )
    if moe:
        return Qwen3MoeConfig(
            architectures=["Qwen3MoeForCausalLM"],
            num_experts=QWEN3_NUM_EXPERTS,
            num_experts_per_tok=2,
            moe_intermediate_size=INTERMEDIATE_SIZE,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            norm_topk_prob=True,
            **kwargs,
        )
    return Qwen3Config(architectures=["Qwen3ForCausalLM"], **kwargs)


def _qwen3_checkpoint(config: PretrainedConfig, precision: str, seed: int = 0) -> Weights:
    """The HF model's weights, experts per expert, every projection in the precision's weight
    format."""
    state = per_expert(hf_checkpoint(config, seed=seed))
    if precision == "fp8_block_scales":
        return quantize_fp8_block(state, _QUANTIZED_WEIGHT)
    if precision == "nvfp4":
        return quantize_nvfp4(state, _QUANTIZED_WEIGHT, _FUSED_GROUP, NVFP4_BLOCK_SIZE)
    return state


_QUANT_CONFIGS = {
    "bf16": lambda: QuantConfig(),
    "fp8": lambda: QuantConfig(quant_algo=QuantAlgo.FP8),
    "fp8_block_scales": lambda: QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128),
    "nvfp4": lambda: QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=NVFP4_BLOCK_SIZE),
}
QWEN3_PRECISIONS = [
    pytest.param(name, marks=skip_pre_blackwell) if name in BLACKWELL_ONLY_PRECISIONS else name
    for name in ["bf16", "fp8_block_scales", "nvfp4"]
]


def _build_qwen3(
    config: PretrainedConfig, precision: str, moe_tactic: str | None = None
) -> tuple[nn.Module, ModelConfig, Any]:
    """A freshly built model, its config and its mapper, not yet bound. ``moe_tactic`` defaults to
    ``default_moe_tactic``."""
    quant_config = _QUANT_CONFIGS[precision]()
    moe = config.architectures[0] == "Qwen3MoeForCausalLM"
    model_class = Qwen3MoeForCausalLM if moe else Qwen3ForCausalLM
    if moe_tactic is None:
        moe_tactic = default_moe_tactic(precision)
    model_config = ModelConfig(
        pretrained_config=config,
        quant_config=quant_config,
        attn_backend="TRTLLM",
        max_seq_len=32,
        max_num_tokens=8,
        force_dynamic_quantization=precision == "nvfp4",
        **(moe_kwargs(moe_tactic, quant_config, config.architectures[0]) if moe else {}),
    )
    model = model_class(model_config).cuda()
    # The mapper the checkpoint loader picks for this architecture.
    mapper = AutoCheckpointMapper.get(CheckpointFormat.HF, config.architectures[0])
    return model, model_config, mapper


def _make_model(
    config: PretrainedConfig, precision: str, moe_tactic: str | None = None
) -> tuple[nn.Module, Any]:
    return bind_mapper(*_build_qwen3(config, precision, moe_tactic))


@requires_hopper
@pytest.mark.parametrize("precision", QWEN3_PRECISIONS)
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
def test_qwen3_bucketed_refit_matches_single_shot_load(
    moe: bool, precision: str, reverse: bool
) -> None:
    config = _qwen3_config(moe)
    check_bucketed_refit(
        lambda: _make_model(config, precision), _qwen3_checkpoint(config, precision), (reverse,)
    )


@requires_hopper
@pytest.mark.parametrize("precision", QWEN3_PRECISIONS)
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_qwen3_bucketed_refit_detects_an_undelivered_weight(moe: bool, precision: str) -> None:
    config = _qwen3_config(moe)
    # A projection of the dense MLP, or one expert's down projection.
    lost = "mlp.experts.0.down_proj.weight" if moe else "mlp.up_proj.weight"
    check_undelivered_weight_detected(
        lambda: _make_model(config, precision), _qwen3_checkpoint(config, precision), lost
    )


# Parameters that hold a calibration value rather than a weight; ``initialize_dummy_weights``
# skips them, and a checkpoint of the formats tested here ships the input scales but no KV scale.
_CALIBRATION_SUFFIXES = (".input_scale", ".inv_input_scale", ".kv_scales", ".inv_kv_scales")
_KV_SCALE_SUFFIXES = (".kv_scales", ".inv_kv_scales")
_SENTINEL = 3.0


def _scalars(model: nn.Module, suffixes: tuple[str, ...]) -> list[str]:
    """Names of the parameters of ``model`` that end in one of ``suffixes``."""
    return [name for name, _ in model.named_parameters() if name.endswith(suffixes)]


def _assert_scalars_equal(model: nn.Module, names: list[str], value: float, when: str) -> None:
    """Looks each name up in the model's current parameters: a registered scale that was replaced
    is checked as it is now."""
    params = dict(model.named_parameters())
    for name in names:
        assert torch.equal(params[name], torch.full_like(params[name], value)), f"{name} {when}"


@requires_hopper
@pytest.mark.parametrize("precision", ["fp8", pytest.param("nvfp4", marks=skip_pre_blackwell)])
def test_dummy_initialization_leaves_the_calibration_scalars_alone(precision: str) -> None:
    """A random input scale breaks the FP8 activations and a random KV scale corrupts every cached
    key and value, so ``initialize_dummy_weights`` must not touch them while it fills the weights."""
    model, _, _ = _build_qwen3(_qwen3_config(False), precision)
    names = _scalars(model, _CALIBRATION_SUFFIXES)
    assert names
    params = dict(model.named_parameters())
    weight = next(
        p for n, p in params.items() if n.endswith(".weight") and p.dtype == torch.bfloat16
    )
    for name in names:
        params[name].data.fill_(_SENTINEL)
    weight.data.zero_()

    initialize_dummy_weights(model)

    assert torch.count_nonzero(weight), "dummy initialization did not fill the weights"
    _assert_scalars_equal(model, names, _SENTINEL, "after dummy initialization")


@pytest.mark.parametrize(
    "make_model, checkpoint",
    [
        pytest.param(
            lambda: _make_model(_qwen3_config(False), "nvfp4"),
            lambda: _qwen3_checkpoint(_qwen3_config(False), "nvfp4"),
            marks=[requires_cuda, skip_pre_blackwell],
            id="qwen3-nvfp4",
        ),
        pytest.param(
            lambda: _nemotron_h_model_and_mapper("fp8"),
            lambda: _nemotron_h_checkpoint(precision="fp8"),
            marks=[requires_cuda, skip_pre_hopper],
            id="nemotron_h-fp8",
        ),
    ],
)
def test_refit_leaves_the_kv_scales_a_checkpoint_does_not_ship_alone(
    make_model: ModelFactory, checkpoint: Callable[[], Weights]
) -> None:
    """The checkpoints tested here carry no KV cache scale, so a refit delivers none and every one
    must stay as the engine had it."""
    model, mapper = make_model()
    names = _scalars(model, _KV_SCALE_SUFFIXES)
    assert names
    params = dict(model.named_parameters())
    for name in names:
        params[name].data.fill_(_SENTINEL)

    refit(model, mapper, buckets_by_kind(checkpoint()))

    _assert_scalars_equal(model, names, _SENTINEL, "after a refit")


@requires_hopper
@pytest.mark.parametrize(
    "precision, moe_tactic", moe_tactic_cases(["bf16", "fp8_block_scales", "nvfp4"])
)
@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
def test_qwen3_moe_backends_bucketed_refit_matches_single_shot_load(
    precision: str, moe_tactic: str, reverse: bool
) -> None:
    skip_unless_new_moe_tactic_runs_here(precision, moe_tactic)
    config = _qwen3_config(True)
    check_bucketed_refit(
        lambda: _make_model(config, precision, moe_tactic),
        _qwen3_checkpoint(config, precision),
        (reverse,),
    )


@requires_hopper
@pytest.mark.parametrize(
    "moe_tactic",
    # TRTLLM-Gen converts all experts on each refit, so it does not support a partial refit.
    [tactic for tactic in MOE_TACTICS["nvfp4"] if tactic != "trtllm_gen"],
)
@skip_pre_blackwell
def test_qwen3_moe_partial_refit_matches_load_of_the_merged_checkpoint(moe_tactic: str) -> None:
    """A refit of one expert keeps the other experts, also those of a layer that it omits."""
    skip_unless_moe_tactic_runs_here(moe_tactic)
    config = _qwen3_config(True)
    config.num_hidden_layers = 2
    checkpoint = _qwen3_checkpoint(config, "nvfp4")
    update = {
        name: tensor
        for name, tensor in _qwen3_checkpoint(config, "nvfp4", seed=1).items()
        if ".layers.0.mlp.experts.1." in name
    }
    assert update

    reference, mapper = _make_model(config, "nvfp4", moe_tactic)
    refit(reference, mapper, [{**checkpoint, **update}])
    expected = model_state(reference)
    del reference, mapper

    model, mapper = _make_model(config, "nvfp4", moe_tactic)
    refit(model, mapper, [checkpoint])
    refit(model, mapper, [update])
    assert_same_state(model, expected, "partial refit")


# ---------------------------------------------------------------------------------------------
# Qwen3.5
# ---------------------------------------------------------------------------------------------


def test_qwen35_vl_propagates_partial_loading_to_vision_encoder() -> None:
    model = SimpleNamespace(
        mm_encoder=MagicMock(),
        llm=MagicMock(),
    )
    model.llm.model_config = MagicMock()
    mapper = Qwen3_5MoeHfWeightMapper()
    mapper._model = model.llm

    _Qwen3_5VLModel.load_weights(
        model,
        {},
        mapper,
        allow_partial_loading=True,
    )

    model.mm_encoder.load_weights.assert_called_once_with({}, allow_partial_loading=True)
    assert model.llm.load_weights.call_args.kwargs["allow_partial_loading"] is True


class _VisualStub(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_heads=2)


def test_qwen3_vision_loader_propagates_partial_loading() -> None:
    model = Qwen3VisionModelBase.__new__(Qwen3VisionModelBase)
    nn.Module.__init__(model)
    model.visual = _VisualStub()
    weights = {
        "model.visual.blocks.0.attn.qkv.weight": torch.empty(6, 2),
    }

    with patch(
        "tensorrt_llm._torch.models.modeling_qwen3vl._load_weights_impl"
    ) as load_weights_impl:
        model.load_weights(weights, allow_partial_loading=True)

    assert load_weights_impl.call_args.kwargs["allow_partial_loading"] is True
    converted_weights = load_weights_impl.call_args.args[1]
    assert converted_weights["blocks.0.attn.q_proj.weight"].shape == (2, 2)
    assert converted_weights["blocks.0.attn.k_proj.weight"].shape == (2, 2)
    assert converted_weights["blocks.0.attn.v_proj.weight"].shape == (2, 2)


def test_qwen35_partial_block_fp8_qkvz_waits_for_weights_and_scales() -> None:
    mapper = Qwen3_5MoeHfWeightMapper()
    prefix = "model.layers.0.linear_attn.in_proj_"
    qkv_weight = torch.empty(4, 2, dtype=torch.float8_e4m3fn)
    z_weight = torch.empty(2, 2, dtype=torch.float8_e4m3fn)
    qkv_scale = torch.empty(3, 1, dtype=torch.float32)
    z_scale = torch.empty(1, 1, dtype=torch.float32)

    mapper.begin_update_weights()
    assert not mapper._stage_partial_split_projections(
        {f"{prefix}qkv.weight": qkv_weight}, QuantAlgo.FP8_BLOCK_SCALES
    )
    assert not mapper._stage_partial_split_projections(
        {f"{prefix}z.weight": z_weight}, QuantAlgo.FP8_BLOCK_SCALES
    )
    assert not mapper._stage_partial_split_projections(
        {f"{prefix}qkv.weight_scale_inv": qkv_scale},
        QuantAlgo.FP8_BLOCK_SCALES,
    )
    ready = mapper._stage_partial_split_projections(
        {f"{prefix}z.weight_scale_inv": z_scale},
        QuantAlgo.FP8_BLOCK_SCALES,
    )

    assert ready == {
        f"{prefix}qkv.weight": qkv_weight,
        f"{prefix}z.weight": z_weight,
        f"{prefix}qkv.weight_scale_inv": qkv_scale,
        f"{prefix}z.weight_scale_inv": z_scale,
    }
    mapper.finalize_update_weights()


def test_qwen35_partial_bf16_qkvz_does_not_wait_for_scales() -> None:
    mapper = Qwen3_5MoeHfWeightMapper()
    prefix = "model.layers.0.linear_attn.in_proj_"
    qkv_weight = torch.empty(4, 2, dtype=torch.bfloat16)
    z_weight = torch.empty(2, 2, dtype=torch.bfloat16)

    mapper.begin_update_weights()
    assert not mapper._stage_partial_split_projections(
        {f"{prefix}qkv.weight": qkv_weight}, QuantAlgo.FP8_BLOCK_SCALES
    )
    ready = mapper._stage_partial_split_projections(
        {f"{prefix}z.weight": z_weight}, QuantAlgo.FP8_BLOCK_SCALES
    )

    assert ready == {
        f"{prefix}qkv.weight": qkv_weight,
        f"{prefix}z.weight": z_weight,
    }
    mapper.finalize_update_weights()


# ---------------------------------------------------------------------------------------------
# A whole refit of a tiny hybrid model, without an engine.
#
# Qwen3.5 interleaves GDN (linear attention) and full attention layers, each followed by a MoE
# with a shared expert. Two layers, one of each kind, hold every module type of the 40-layer
# checkpoint (the MTP head and the vision tower aside), so this is the smallest model whose
# refit covers the whole architecture.
#
# The refit is driven as ``WorkerExtension.update_weights`` drives it, including the HF weight
# mapper that keeps projection groups (GDN ``in_proj_qkv`` / ``z`` / ``b`` / ``a``, fused expert
# tensors) across the buckets of one update. The result must be bitwise the single-shot load.
#
# Four checkpoint layouts reach the mapper, each on its own branch:
#
# * ``bf16``: the raw HF checkpoint, routed experts as fused ``gate_up_proj`` / ``down_proj``.
# * ``fp8_block_scales``: per-expert ``gate_proj`` / ``up_proj`` / ``down_proj`` with
#   ``weight_scale_inv``, every projection quantized; the mapper dequantizes the GDN
#   ``in_proj_qkv`` / ``z``.
# * ``mxfp8`` / ``nvfp4``: per expert, every projection quantized but the GDN's ``in_proj_qkv`` /
#   ``in_proj_z``: the mapper packs those only from FP8 block scales (see ``_NO_GDN_INPUT``).
# ---------------------------------------------------------------------------------------------


QWEN35_PRECISIONS = [
    pytest.param(name, marks=skip_pre_blackwell) if name in BLACKWELL_ONLY_PRECISIONS else name
    for name in ["bf16", "fp8_block_scales", "mxfp8", "nvfp4"]
]
QWEN35_HIDDEN = 256
QWEN35_NUM_EXPERTS = 4
QWEN35_MOE_INTERMEDIATE = 256
QWEN35_SHARED_INTERMEDIATE = 256
# GDN: key_dim = heads * head_dim for q and k, value_dim for v and z. A head spans whole 128-wide
# scale blocks, as in the real model: the mapper packs the block scales per key-head group.
LINEAR_KEY_HEADS, LINEAR_VALUE_HEADS = 2, 4
LINEAR_KEY_DIM, LINEAR_VALUE_DIM = 128, 128
QWEN35_CONV_KERNEL = 4
QWEN35_ATTN_HEADS, QWEN35_ATTN_KV_HEADS, QWEN35_ATTN_HEAD_DIM = 2, 1, 128
QWEN35_LAYER_TYPES = ["linear_attention", "full_attention"]
MXFP8_BLOCK_SIZE = 32

_PREFIX = "model.language_model."
# The projections a quantized checkpoint quantizes: attention, GDN, the shared expert and the
# routed experts. The router, the convolution, the GDN gates, the embeddings and ``lm_head`` stay
# in BF16.
_PROJECTION = re.compile(
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|shared_expert\.(gate|up|down)_proj|experts\.\d+\.(gate|up|down)_proj)\.weight$"
)
# MXFP8 and NVFP4 checkpoints: ``in_proj_qkv`` / ``in_proj_z`` stay BF16, as the mapper cannot pack
# their per-row (MXFP8) or per-tensor (NVFP4) scales; the rest of the model is quantized.
_NO_GDN_INPUT = re.compile(
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.out_proj|shared_expert\.(gate|up|down)_proj"
    r"|experts\.\d+\.(gate|up|down)_proj)\.weight$"
)
_GDN_INPUT = ["*linear_attn.in_proj_qkv", "*linear_attn.in_proj_z"]
# q/k/v of the attention are fused into one module, and gate/up of one expert or shared expert:
# one NVFP4 ``weight_scale_2`` each.
_QWEN35_FUSED_GROUP = re.compile(r"(.*)(?:q_proj|k_proj|v_proj|gate_proj|up_proj)\.weight$")
# What a quantized model leaves in BF16.
_QWEN35_NOT_QUANTIZED = [
    "*linear_attn.conv1d",
    "*linear_attn.in_proj_a",
    "*linear_attn.in_proj_b",
    "*mlp.gate",
    "*mlp.shared_expert_gate",
    "*embed_tokens*",
    "lm_head",
]


def _quantization_config(precision: str) -> dict | None:
    """The checkpoint's ``quantization_config``, as its ``config.json`` carries it."""
    if precision == "fp8_block_scales":
        not_converted = ["lm_head", f"{_PREFIX}embed_tokens"]
        for layer in range(len(QWEN35_LAYER_TYPES)):
            p = f"{_PREFIX}layers.{layer}."
            not_converted += [
                p + "linear_attn.conv1d",
                p + "linear_attn.in_proj_a",
                p + "linear_attn.in_proj_b",
                p + "mlp.gate",
                p + "mlp.shared_expert_gate",
            ]
        return {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": not_converted,
        }
    if precision == "mxfp8":
        return {
            "quant_method": "mxfp8",
            "weight_block_size": [1, MXFP8_BLOCK_SIZE],
            "ignored_layers": [*_QWEN35_NOT_QUANTIZED, *_GDN_INPUT],
        }
    return None


# The text model's config, shared by the engine's config and the HF reference model.
_TEXT_CONFIG = dict(
    vocab_size=128,
    hidden_size=QWEN35_HIDDEN,
    num_hidden_layers=len(QWEN35_LAYER_TYPES),
    layer_types=QWEN35_LAYER_TYPES,
    num_attention_heads=QWEN35_ATTN_HEADS,
    num_key_value_heads=QWEN35_ATTN_KV_HEADS,
    head_dim=QWEN35_ATTN_HEAD_DIM,
    attn_output_gate=True,
    linear_num_key_heads=LINEAR_KEY_HEADS,
    linear_num_value_heads=LINEAR_VALUE_HEADS,
    linear_key_head_dim=LINEAR_KEY_DIM,
    linear_value_head_dim=LINEAR_VALUE_DIM,
    linear_conv_kernel_dim=QWEN35_CONV_KERNEL,
    num_experts=QWEN35_NUM_EXPERTS,
    num_experts_per_tok=2,
    moe_intermediate_size=QWEN35_MOE_INTERMEDIATE,
    shared_expert_intermediate_size=QWEN35_SHARED_INTERMEDIATE,
    mlp_only_layers=[],
    max_position_embeddings=64,
    rope_parameters=dict(rope_theta=10000.0, partial_rotary_factor=0.25),
    tie_word_embeddings=False,
)


def _qwen35_config(precision: str) -> tuple[PretrainedConfig, QuantConfig | None]:
    """The model's config and quant config, normalized as the engine normalizes a checkpoint's."""
    raw = dict(
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        vision_config=dict(depth=1),
        text_config=dict(
            _TEXT_CONFIG,
            model_type="qwen3_5_moe_text",
            mtp_num_hidden_layers=0,
            torch_dtype="bfloat16",
        ),
    )
    quantization_config = _quantization_config(precision)
    if quantization_config is not None:
        raw["quantization_config"] = quantization_config
    flat = Qwen35ConfigCompat.normalize(raw)
    config = Qwen3NextConfig.from_dict(flat)
    if precision == "nvfp4":
        return config, QuantConfig(
            quant_algo=QuantAlgo.NVFP4,
            group_size=NVFP4_BLOCK_SIZE,
            exclude_modules=[*_QWEN35_NOT_QUANTIZED, *_GDN_INPUT],
        )
    if quantization_config is None:
        return config, None
    quant_config, _ = ModelConfig._load_hf_quant_config(
        flat["quantization_config"], None, architecture="Qwen3_5MoeForCausalLM"
    )
    return config, quant_config


def _hf_checkpoint(seed: int = 0) -> dict[str, torch.Tensor]:
    """The raw HF BF16 checkpoint, the vision tower left out: routed experts as fused
    ``gate_up_proj`` / ``down_proj``. The text-only HF model names its weights ``model.*``; the
    full model, and so the checkpoint, ``model.language_model.*``."""
    return hf_checkpoint(
        Qwen3_5MoeTextConfig(**_TEXT_CONFIG),
        HFQwen3_5MoeForCausalLM,
        seed=seed,
        rename=lambda name: (
            _PREFIX + name.removeprefix("model.") if name.startswith("model.") else name
        ),
    )


def _qwen35_checkpoint(precision: str) -> dict[str, torch.Tensor]:
    state = _hf_checkpoint()
    if precision == "bf16":
        return state
    state = per_expert(state)
    if precision == "fp8_block_scales":
        return quantize_fp8_block(state, _PROJECTION)
    if precision == "nvfp4":
        return quantize_nvfp4(state, _NO_GDN_INPUT, _QWEN35_FUSED_GROUP, NVFP4_BLOCK_SIZE)
    return quantize_mxfp8(state, _NO_GDN_INPUT, MXFP8_BLOCK_SIZE)


def _qwen35_model_and_mapper(
    precision: str, moe_tactic: str | None = None
) -> tuple[nn.Module, Any]:
    """``moe_tactic`` defaults to ``default_moe_tactic``."""
    config, quant_config = _qwen35_config(precision)
    if moe_tactic is None:
        moe_tactic = default_moe_tactic(precision)
    model_config = ModelConfig(
        pretrained_config=config,
        quant_config=quant_config if quant_config is not None else QuantConfig(),
        force_dynamic_quantization=precision == "nvfp4",
        attn_backend="TRTLLM",
        max_seq_len=64,
        max_num_tokens=8,
        # As the model loader builds it: weights are created after the quant config's excluded
        # modules (conv1d, the router, ...) are known.
        skip_create_weights_in_init=True,
        **moe_kwargs(moe_tactic, quant_config, "Qwen3_5MoeForCausalLM"),
    )
    model = Qwen3_5MoeForCausalLM(model_config).cuda()
    return bind_mapper(model, model_config, Qwen3_5MoeHfWeightMapper())


def _is_expert_down_proj(name: str) -> bool:
    """The first expert's down projection: BF16 carries the experts fused, the quantized
    checkpoints one projection per expert."""
    return bool(re.search(r"\.experts\.(0\.)?down_proj", name)) and "_scale" not in name


@requires_hopper
@pytest.mark.parametrize("precision", QWEN35_PRECISIONS)
@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
def test_qwen35_bucketed_refit_matches_single_shot_load(precision: str, reverse: bool) -> None:
    check_bucketed_refit(
        lambda: _qwen35_model_and_mapper(precision), _qwen35_checkpoint(precision), (reverse,)
    )


@requires_hopper
@pytest.mark.parametrize("precision", QWEN35_PRECISIONS)
def test_qwen35_bucketed_refit_detects_an_undelivered_weight(precision: str) -> None:
    check_undelivered_weight_detected(
        lambda: _qwen35_model_and_mapper(precision),
        _qwen35_checkpoint(precision),
        _is_expert_down_proj,
    )


@requires_hopper
@pytest.mark.parametrize(
    "precision, moe_tactic", moe_tactic_cases(["bf16", "fp8_block_scales", "mxfp8", "nvfp4"])
)
@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
def test_qwen35_moe_backends_bucketed_refit_matches_single_shot_load(
    precision: str, moe_tactic: str, reverse: bool
) -> None:
    skip_unless_new_moe_tactic_runs_here(precision, moe_tactic)
    check_bucketed_refit(
        lambda: _qwen35_model_and_mapper(precision, moe_tactic),
        _qwen35_checkpoint(precision),
        (reverse,),
    )


@requires_hopper
def test_qwen35_abort_drops_the_projections_the_mapper_staged() -> None:
    checkpoint = _qwen35_checkpoint("fp8_block_scales")
    reference = _Session(*_qwen35_model_and_mapper("fp8_block_scales"))
    reference.update([checkpoint])
    expected = model_state(reference.model)

    session = _Session(*_qwen35_model_and_mapper("fp8_block_scales"))
    mapper = session.loader.weight_mapper
    # The mapper holds a GDN projection back until the rest of its group has arrived.
    staged = {name: t for name, t in checkpoint.items() if "linear_attn.in_proj_qkv" in name}
    assert staged
    session.extension.update_weights(session.handles(staged))
    assert mapper._partial_split_weights
    with pytest.raises(ValueError, match="not found in ipc_handles"):
        session.extension.update_weights({"no-such-device": []})
    assert not mapper._partial_split_weights

    session.update(buckets_by_kind(checkpoint))

    assert_same_state(session.model, expected, "session after an abort")


# ---------------------------------------------------------------------------------------------
# Nemotron-H
# ---------------------------------------------------------------------------------------------


NEMOTRON_H_LAYER_TYPES = ["mamba", "moe", "attention"]
VOCAB = 128
NEMOTRON_H_HIDDEN = 256
MAMBA_HEADS, MAMBA_HEAD_DIM = 4, 64
SSM_STATE, N_GROUPS, NEMOTRON_H_CONV_KERNEL = 128, 2, 4
NEMOTRON_H_NUM_EXPERTS, LATENT = 4, 128
NEMOTRON_H_MOE_INTERMEDIATE, NEMOTRON_H_SHARED_INTERMEDIATE = 256, 256
NEMOTRON_H_ATTN_HEADS, NEMOTRON_H_ATTN_KV_HEADS, NEMOTRON_H_ATTN_HEAD_DIM = 2, 1, 128


def _nemotron_h_config() -> NemotronHConfig:
    return NemotronHConfig(
        architectures=["NemotronHForCausalLM"],
        layers_block_type=NEMOTRON_H_LAYER_TYPES,
        vocab_size=VOCAB,
        hidden_size=NEMOTRON_H_HIDDEN,
        intermediate_size=NEMOTRON_H_MOE_INTERMEDIATE,
        mamba_num_heads=MAMBA_HEADS,
        mamba_head_dim=MAMBA_HEAD_DIM,
        ssm_state_size=SSM_STATE,
        n_groups=N_GROUPS,
        conv_kernel=NEMOTRON_H_CONV_KERNEL,
        chunk_size=128,
        n_routed_experts=NEMOTRON_H_NUM_EXPERTS,
        moe_intermediate_size=NEMOTRON_H_MOE_INTERMEDIATE,
        num_experts_per_tok=2,
        moe_shared_expert_intermediate_size=NEMOTRON_H_SHARED_INTERMEDIATE,
        moe_latent_size=LATENT,
        n_shared_experts=1,
        mlp_hidden_act="relu2",
        routed_scaling_factor=1.0,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        num_attention_heads=NEMOTRON_H_ATTN_HEADS,
        num_key_value_heads=NEMOTRON_H_ATTN_KV_HEADS,
        head_dim=NEMOTRON_H_ATTN_HEAD_DIM,
        use_conv_bias=True,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )


# The projections a quantized checkpoint quantizes: the Mamba2 and MoE projections, the experts
# and the attention. The router, the convolution, the norms, the embeddings and ``lm_head`` stay
# in BF16.
_NEMOTRON_H_QUANTIZED_WEIGHT = re.compile(
    r"(in_proj|out_proj|q_proj|k_proj|v_proj|o_proj|up_proj|down_proj"
    r"|fc1_latent_proj|fc2_latent_proj)\.weight$"
)
_NEMOTRON_H_FUSED_GROUP = re.compile(r"(.*)(?:q_proj|k_proj|v_proj)\.weight$")
# Per-tensor FP8, as the released Nemotron-H checkpoints carry it: their relu2 experts have no
# FP8 block-scale MoE backend.
NEMOTRON_H_PRECISIONS = ["bf16", "fp8", pytest.param("nvfp4", marks=skip_pre_blackwell)]


def _nemotron_h_checkpoint(seed: int = 0, precision: str = "bf16") -> dict[str, torch.Tensor]:
    """The HF model's weights as the on-disk checkpoint carries them: ``backbone.*`` names and
    per-expert ``up_proj`` / ``down_proj``, in the precision's weight format."""
    state = hf_checkpoint(
        _nemotron_h_config(), seed=seed, rename=lambda name: re.sub(r"^model\.", "backbone.", name)
    )
    state = per_expert(state)
    if precision == "fp8":
        return quantize_fp8_per_tensor(state, _NEMOTRON_H_QUANTIZED_WEIGHT)
    if precision == "nvfp4":
        return quantize_nvfp4(
            state, _NEMOTRON_H_QUANTIZED_WEIGHT, _NEMOTRON_H_FUSED_GROUP, NVFP4_BLOCK_SIZE
        )
    return state


def _nemotron_h_model_and_mapper(
    precision: str = "bf16", moe_tactic: str = "cutlass"
) -> tuple[nn.Module, Any]:
    config = _nemotron_h_config()
    quant_config = _QUANT_CONFIGS[precision]()
    model_config = ModelConfig(
        pretrained_config=config,
        quant_config=quant_config,
        attn_backend="TRTLLM",
        max_seq_len=64,
        max_num_tokens=8,
        force_dynamic_quantization=precision == "nvfp4",
        **moe_kwargs(moe_tactic, quant_config, "NemotronHForCausalLM"),
        # As the model loader builds it: weights are created once the quant config's excluded
        # modules are known.
        skip_create_weights_in_init=True,
    )
    model = NemotronHForCausalLM(model_config).cuda()
    mapper = AutoCheckpointMapper.get(CheckpointFormat.HF, "NemotronHForCausalLM")
    return bind_mapper(model, model_config, mapper)


def _mamba_mixer(model: nn.Module) -> nn.Module:
    mixers = [m for m in model.modules() if type(m).__name__ == "Mamba2Mixer"]
    assert len(mixers) == 1
    return mixers[0]


@requires_hopper
@pytest.mark.parametrize("precision", NEMOTRON_H_PRECISIONS)
def test_nemotron_h_bucketed_refit_matches_single_shot_load(precision: str) -> None:
    check_bucketed_refit(
        lambda: _nemotron_h_model_and_mapper(precision),
        _nemotron_h_checkpoint(precision=precision),
        reverse_orders=(False, True),
    )


@requires_hopper
@pytest.mark.parametrize(
    "precision, lost",
    [
        ("bf16", "mixer.A_log"),
        ("bf16", "mixer.in_proj.weight"),
        ("bf16", "mixer.experts.0.down_proj.weight"),
        ("bf16", "mixer.q_proj.weight"),
        # A quantized weight and its scale travel in separate buckets; losing either must show.
        ("fp8", "mixer.in_proj.weight"),
        ("fp8", "mixer.in_proj.weight_scale"),
        pytest.param("nvfp4", "mixer.experts.0.up_proj.weight_scale", marks=skip_pre_blackwell),
    ],
)
def test_nemotron_h_bucketed_refit_detects_an_undelivered_weight(precision: str, lost: str) -> None:
    """One weight of each layer kind, and the one the Mamba2 mixer derives state from."""
    check_undelivered_weight_detected(
        lambda: _nemotron_h_model_and_mapper(precision),
        _nemotron_h_checkpoint(precision=precision),
        lost,
    )


@requires_hopper
def test_mamba_derived_state_follows_each_refit_in_place() -> None:
    """Finalizing recomputes the expanded ``A`` / ``dt_bias`` / ``D`` from the loaded weights, and
    writes them where they already live: a CUDA graph captured them at those addresses."""
    model, mapper = _nemotron_h_model_and_mapper()
    mixer = _mamba_mixer(model)
    prefix = "backbone.layers.0.mixer."

    first = _nemotron_h_checkpoint(seed=1)
    # Each source tensor changes by a known amount, so a derived buffer that was not recomputed
    # cannot match the second checkpoint.
    second = dict(_nemotron_h_checkpoint(seed=2))
    second[prefix + "A_log"] = first[prefix + "A_log"] + 0.5
    second[prefix + "dt_bias"] = first[prefix + "dt_bias"] + 1
    second[prefix + "D"] = first[prefix + "D"] + 1

    def expected(checkpoint: Weights) -> dict[str, torch.Tensor]:
        a = -torch.exp(checkpoint[prefix + "A_log"].float())
        return {
            "_A_expanded": a.view(-1, 1, 1).expand_as(mixer._A_expanded),
            "_dt_bias_expanded": checkpoint[prefix + "dt_bias"]
            .float()
            .view(-1, 1)
            .expand_as(mixer._dt_bias_expanded),
            "_D_expanded": checkpoint[prefix + "D"]
            .float()
            .view(-1, 1)
            .expand_as(mixer._D_expanded),
        }

    def assert_derived(checkpoint: Weights) -> None:
        for name, value in expected(checkpoint).items():
            torch.testing.assert_close(getattr(mixer, name), value, rtol=0, atol=0, msg=name)

    def addresses_of() -> dict[str, int]:
        return {name: getattr(mixer, name).data_ptr() for name in expected(first)}

    addresses = addresses_of()
    refit(model, mapper, buckets_by_kind(first))
    assert addresses_of() == addresses
    assert_derived(first)
    for name, value in expected(second).items():
        assert not torch.equal(getattr(mixer, name), value), name

    refit(model, mapper, buckets_by_kind(second, reverse=True))

    assert addresses_of() == addresses
    assert_derived(second)


@requires_hopper
@pytest.mark.parametrize(
    "precision, moe_tactic", moe_tactic_cases(["bf16", "nvfp4"], exclude_tactic="cutlass")
)
def test_nemotron_h_moe_backends_bucketed_refit_matches_single_shot_load(
    precision: str, moe_tactic: str
) -> None:
    # The unpinned test covers CUTLASS, the default for all three Nemotron-H precisions.
    skip_unless_moe_tactic_runs_here(moe_tactic)
    check_bucketed_refit(
        lambda: _nemotron_h_model_and_mapper(precision, moe_tactic),
        _nemotron_h_checkpoint(precision=precision),
        reverse_orders=(False, True),
    )


# ---------------------------------------------------------------------------------------------
# WorkerExtension.update_weights over a tiny model
# ---------------------------------------------------------------------------------------------


# One dense BF16 model and one FP8 block-scale MoE model: the session logic does not depend on
# the precision, and the two differ in which modules run post-load hooks.
CASES = [
    pytest.param(False, "bf16", id="dense-bf16"),
    pytest.param(True, "fp8_block_scales", id="moe-fp8_block_scales"),
]


def _qwen3_session(moe: bool, precision: str) -> _Session:
    return _Session(*_make_model(_qwen3_config(moe), precision))


def _reference_state(moe: bool, precision: str, checkpoint: Weights) -> dict[str, TensorState]:
    session = _qwen3_session(moe, precision)
    session.update([checkpoint])
    return model_state(session.model)


@requires_hopper
@pytest.mark.parametrize("moe, precision", CASES)
def test_bucketed_session_matches_single_shot_and_resets_the_cache_once(
    moe: bool, precision: str
) -> None:
    checkpoint = _qwen3_checkpoint(_qwen3_config(moe), precision)
    expected = _reference_state(moe, precision, checkpoint)
    assert any(torch.count_nonzero(t.bits) for t in expected.values())

    session = _qwen3_session(moe, precision)
    buckets = buckets_by_kind(checkpoint)
    assert len(buckets) > 1
    for bucket in buckets:
        session.extension.update_weights(session.handles(bucket))
        assert session.in_session
        session.engine.reset_prefix_cache.assert_not_called()
    session.loader.finalize_update_weights.assert_not_called()

    session.extension.update_weights(None)

    assert not session.in_session
    # Requests resume after finalization, so cached vision outputs must be invalidated then.
    assert session.call_order[-2:] == ["finalize", "invalidate"]
    session.loader.begin_update_weights.assert_called_once_with()
    session.loader.finalize_update_weights.assert_called_once_with()
    session.loader.abort_update_weights.assert_not_called()
    session.engine.reset_prefix_cache.assert_called_once_with()
    session.engine.model_engine.unwrap_compiled_model_for_refit.assert_called_once_with()
    session.engine.model_engine.restore_compiled_model_after_refit.assert_called_once()
    assert_same_state(session.model, expected, "bucketed session")


@requires_hopper
@pytest.mark.parametrize("moe, precision", CASES)
def test_each_session_begins_and_finishes_on_its_own(moe: bool, precision: str) -> None:
    config = _qwen3_config(moe)
    first, second = _qwen3_checkpoint(config, precision, 1), _qwen3_checkpoint(config, precision, 2)
    expected_first = _reference_state(moe, precision, first)
    expected_second = _reference_state(moe, precision, second)
    # A second session that loaded nothing, or the first checkpoint again, must not pass.
    assert any(
        not torch.equal(t.bits, expected_first[name].bits) for name, t in expected_second.items()
    )

    session = _qwen3_session(moe, precision)
    session.update(buckets_by_kind(first))
    assert_same_state(session.model, expected_first, "first session")
    session.update(buckets_by_kind(second, reverse=True))

    assert session.loader.begin_update_weights.call_count == 2
    assert session.loader.finalize_update_weights.call_count == 2
    assert session.engine.reset_prefix_cache.call_count == 2
    assert_same_state(session.model, expected_second, "second session")


@requires_hopper
def test_a_failed_bucket_aborts_the_session_and_the_next_one_starts_clean() -> None:
    checkpoint = _qwen3_checkpoint(_qwen3_config(False), "bf16")
    expected = _reference_state(False, "bf16", checkpoint)

    session = _qwen3_session(False, "bf16")
    unknown_device = {"no-such-device": []}
    with pytest.raises(ValueError, match="not found in ipc_handles"):
        session.extension.update_weights(unknown_device)
    session.loader.abort_update_weights.assert_called_once_with()
    assert not session.in_session
    session.engine.reset_prefix_cache.assert_not_called()

    session.update(buckets_by_kind(checkpoint))

    assert session.loader.begin_update_weights.call_count == 2
    session.engine.reset_prefix_cache.assert_called_once_with()
    assert_same_state(session.model, expected, "session after a failure")
