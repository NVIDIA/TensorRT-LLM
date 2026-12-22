# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 ModelCores' DSpark drafter backbone norms (`m31_dspark_norms`) against a reference fold in the shared
loader, which builds every backbone norm plain and folds ``1 + weight`` into each drafter norm tensor in
`prepare_minimax_dspark_weights` (`_prepare_folding_every_norm` below). The ModelCores build the backbone norms plain
on the shared loader's Gemma modules, for the MiniMax drafter only, and fold their tensors before that loader, which
folds q_norm / k_norm / hidden_norm itself. The loaded tensors, the norm modules (as built and once
loaded) and their outputs must be the same bits; the outputs are those of RMSNorm's own forward on the GPU at the
drafter's TP8 batch-1 and TP4 batch-2 row counts (one block of K + 1 = 8 rows per request), through each layer's two
norms and the final norm in the drafter's order. The fused norm paths' kernels are not run here, only the gates by
which they take a norm. Each ModelCore's call sites are checked with a stand-in drafter: the TP4 and TP8
`build_dspark` build the norms plain, and the TP4 and TP8 `load_dspark_draft_weights` and the DEP ModelCore's
`load_draft_weights` hand the drafter's loader the folded checkpoint (the DEP `spec.install` is checked in
`test_dep_construction.py`). Attention, MLP and embedding are stubbed (they allocate on CUDA at construction and take
no part in the fold)."""

import importlib
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import m31_dspark_norms
from tensorrt_llm._torch.models import modeling_dspark
from tensorrt_llm._torch.models.modeling_dspark import (
    MINIMAX_DSPARK_WEIGHT_PREFIX,
    GQADSparkForCausalLM,
    MiniMaxDSparkForCausalLM,
    dequantize_mxfp8_weight,
    prepare_minimax_dspark_weights,
    remap_minimax_dspark_weight_name,
)
from tensorrt_llm._torch.modules.rms_norm import RMSNorm

HIDDEN = 6144
LAYERS = 5
EPS = 1e-6
TP8_B1_ROWS = 8
TP4_B2_ROWS = 16
#: The checkpoint names of the backbone norms, whose tensors the ModelCores fold.
BACKBONE_NORMS = ("input_layernorm.weight", "post_attention_layernorm.weight", "final_norm.weight")
#: The sm_103 ModelCores' package prefix.
_CORES = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__"


def _prepare_folding_every_norm(weights, dtype):
    """The reference: `prepare_minimax_dspark_weights` folding every drafter norm, backbone norms included."""
    suffixes = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "q_norm.weight",
        "k_norm.weight",
        "hidden_norm.weight",
    )
    renamed = {remap_minimax_dspark_weight_name(k): v for k, v in weights.items()}
    out = {}
    for name, value in renamed.items():
        if name.endswith(".weight_scale_inv"):
            continue
        tensor = value[:] if hasattr(value, "__getitem__") else value
        scale_name = name[: -len(".weight")] + ".weight_scale_inv"
        if name.endswith(".weight") and scale_name in renamed:
            scale = renamed[scale_name]
            scale = scale[:] if hasattr(scale, "__getitem__") else scale
            tensor = dequantize_mxfp8_weight(tensor, scale, dtype)
        elif name.endswith(suffixes) or name in ("norm.weight",):
            tensor = tensor + 1.0
        out[name] = tensor
    return out


def _checkpoint():
    """A drafter checkpoint under its own names: every norm, an MXFP8 projection and a head tensor."""
    g = torch.Generator().manual_seed(0)

    def bf16(*shape):
        return (torch.randn(*shape, generator=g) * 0.3).to(torch.bfloat16)

    p = MINIMAX_DSPARK_WEIGHT_PREFIX
    weights = {
        p + "final_norm.weight": bf16(HIDDEN),
        p + "hidden_norm.weight": bf16(HIDDEN),
        p + "fc.weight": bf16(64, 128),
        p + "markov_head.markov_w1.weight": bf16(HIDDEN),
    }
    for i in range(LAYERS):
        layer = f"{p}layers.{i}.decoder_layer."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[f"{layer}{norm}.weight"] = bf16(HIDDEN)
        for norm in ("q_norm", "k_norm"):
            weights[f"{layer}self_attn.{norm}.weight"] = bf16(128)
        weights[f"{layer}self_attn.o_proj.weight"] = bf16(64, 64).to(torch.float8_e4m3fn)
        scale = torch.full((64, 2), 126, dtype=torch.uint8)
        weights[f"{layer}self_attn.o_proj.weight_scale_inv"] = scale
    return weights


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(-1).view(torch.uint8)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a.cpu()), _bits(b.cpu()))


def _backbone(monkeypatch) -> modeling_dspark.MiniMaxDSparkModel:
    """The shared loader's drafter backbone, its norms built for real."""

    class _Stub(torch.nn.Module):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__()

    for name in ("MiniMaxDSparkAttention", "GatedMLP", "Embedding"):
        monkeypatch.setattr(modeling_dspark, name, _Stub)
    cfg = PretrainedConfig(
        dtype=torch.bfloat16,
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        rms_norm_eps=EPS,
        vocab_size=128,
        intermediate_size=128,
    )
    cfg.torch_dtype = torch.bfloat16
    return modeling_dspark.MiniMaxDSparkModel(ModelConfig(pretrained_config=cfg))


def _drafter(model, cls=MiniMaxDSparkForCausalLM):
    """A DSpark drafter of class ``cls`` around the backbone ``model``; the rest of its constructor is left out."""
    drafter = cls.__new__(cls)
    torch.nn.Module.__init__(drafter)
    drafter.model = model
    return drafter


def _norms(model) -> dict:
    """The backbone norms by loader weight name."""
    norms = {"norm.weight": model.norm}
    for i, layer in enumerate(model.layers):
        norms[f"layers.{i}.input_layernorm.weight"] = layer.input_layernorm
        norms[f"layers.{i}.post_attention_layernorm.weight"] = layer.post_attention_layernorm
    return norms


def _state(norm: RMSNorm) -> dict:
    """The attributes RMSNorm sets itself, the cached Gemma weight its forward reads included."""
    state = {k: v for k, v in vars(norm).items() if not k.startswith("_")}
    state["_fused_norm_weight"] = norm._fused_norm_weight
    return state


def _assert_same_modules(new_norms: dict, old_norms: dict) -> None:
    for name in new_norms:
        assert _state(new_norms[name]) == _state(old_norms[name]), name
        assert _same_bits(new_norms[name].weight, old_norms[name].weight), name


@pytest.mark.cpu_only
def test_the_loaded_tensors_are_the_same_bits():
    weights = _checkpoint()
    folded = m31_dspark_norms.fold_backbone_norm_weights(weights)
    # Only the backbone norms' tensors change; the others are handed on as given.
    assert sorted(k for k in weights if folded[k] is not weights[k]) == sorted(
        k for k in weights if k.endswith(BACKBONE_NORMS)
    )
    old = _prepare_folding_every_norm(weights, torch.bfloat16)
    new = prepare_minimax_dspark_weights(folded, torch.bfloat16)
    assert new.keys() == old.keys()
    for name in old:
        assert _same_bits(new[name], old[name]), name


def _loaded_norms(monkeypatch, device) -> tuple:
    """(new, old) backbone norms by loader weight name, loaded and on ``device``: the shared loader's Gemma modules
    built plain by the ModelCores, and the plain modules of the reference that folds every norm in the loader. Their
    state and tensors must be the same as built, before the checkpoint loads, and once loaded."""
    model = _backbone(monkeypatch)
    assert all(norm.use_gemma for norm in _norms(model).values())
    built = m31_dspark_norms.build_backbone_norms_plain(_drafter(model))
    assert built == 2 * LAYERS + 1
    new_norms = _norms(model)
    old_norms = {
        name: RMSNorm(hidden_size=HIDDEN, eps=EPS, dtype=torch.bfloat16) for name in new_norms
    }
    _assert_same_modules(new_norms, old_norms)
    weights = _checkpoint()
    folded = m31_dspark_norms.fold_backbone_norm_weights(weights)
    new_weights = prepare_minimax_dspark_weights(folded, torch.bfloat16)
    old_weights = _prepare_folding_every_norm(weights, torch.bfloat16)
    with torch.no_grad():
        for name in new_norms:
            new_norms[name].weight.copy_(new_weights[name])
            old_norms[name].weight.copy_(old_weights[name])
    for name in new_norms:
        new_norms[name].to(device)
        old_norms[name].to(device)
    _assert_same_modules(new_norms, old_norms)
    return new_norms, old_norms


@pytest.mark.cpu_only
def test_the_backbone_norms_are_the_same_modules(monkeypatch):
    _loaded_norms(monkeypatch, "cpu")


@pytest.mark.parametrize("rows", [TP8_B1_ROWS, TP4_B2_ROWS], ids=["tp8_b1", "tp4_b2"])
def test_the_backbone_norm_outputs_are_the_same_bits(monkeypatch, rows):
    """RMSNorm's own forward through the drafter's norms in order, its residual form included; not the fused
    kernels the ModelCores run at these norms."""
    # RMSNorm's residual form runs a CUDA kernel.
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    new_norms, old_norms = _loaded_norms(monkeypatch, "cuda")
    g = torch.Generator().manual_seed(1)
    hidden = (torch.randn(rows, HIDDEN, generator=g) * 4.0).to(torch.bfloat16).cuda()
    residual = torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16).cuda()
    outputs = {}
    for side, norms in (("new", new_norms), ("old", old_norms)):
        x, r = hidden.clone(), residual.clone()
        steps = []
        for i in range(LAYERS):
            for kind in ("input_layernorm", "post_attention_layernorm"):
                x, r = norms[f"layers.{i}.{kind}.weight"](x, r)
                steps += [x.clone(), r.clone()]
        steps.append(norms["norm.weight"](x))
        outputs[side] = steps
    assert len(outputs["new"]) == 4 * LAYERS + 1
    for step, (got, want) in enumerate(zip(outputs["new"], outputs["old"])):
        assert _same_bits(got, want), step


def test_the_fused_norm_paths_take_the_backbone_norms(monkeypatch):
    """The gates of the TP4 drafter all-reduce + add + RMSNorm (`stock_norm_applies`) and the DEP add + RMSNorm +
    MXFP8 hand-off (`_plain_norm`), and the plain-norm condition of the engine's fused all-reduce + norm (TP8,
    `DFlashWorker.enable_fused_ar_norm`), take a norm only when it is plain: they decline the shared loader's Gemma
    backbone norms and take the ModelCores'."""
    try:
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.spec.drafter_fused_mxfp8 import (  # noqa: E501
            _plain_norm,
        )
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.comm.m31_draft_ar_norm import (  # noqa: E501
            stock_norm_applies,
        )
    except NoTarget as exc:
        pytest.skip(str(exc))
    model = _backbone(monkeypatch)
    norms = list(_norms(model).values())
    takes = (_plain_norm, stock_norm_applies, lambda n: not getattr(n, "use_gemma", False))
    assert not any(take(norm) for take in takes for norm in norms)
    m31_dspark_norms.build_backbone_norms_plain(_drafter(model))
    assert all(take(norm) for take in takes for norm in norms)


@pytest.mark.cpu_only
def test_a_plain_backbone_is_refused(monkeypatch):
    drafter = _drafter(_backbone(monkeypatch))
    m31_dspark_norms.build_backbone_norms_plain(drafter)
    with pytest.raises(RuntimeError, match="Gemma"):
        m31_dspark_norms.build_backbone_norms_plain(drafter)


@pytest.mark.cpu_only
@pytest.mark.parametrize("kind", ["gqa_dspark", "untyped"])
def test_a_drafter_other_than_the_minimax_one_is_refused(monkeypatch, kind):
    """The fold matches the MiniMax drafter's checkpoint names only, so another drafter's norms are left as built,
    even on the same Gemma backbone."""
    model = _backbone(monkeypatch)
    drafter = (
        _drafter(model, GQADSparkForCausalLM)
        if kind == "gqa_dspark"
        else SimpleNamespace(model=model)
    )
    with pytest.raises(TypeError, match="MiniMax DSpark drafter only"):
        m31_dspark_norms.build_backbone_norms_plain(drafter)
    for name, norm in _norms(model).items():
        assert norm.use_gemma, name
        assert _same_bits(norm.weight, torch.zeros_like(norm.weight)), name


def _core_module(name: str):
    """A sm_103 ModelCore's module (``tp4.dspark``, ``tp8.dspark``, ``dep.modeling``), or a skip where this build does
    not serve it."""
    try:
        return importlib.import_module(_CORES + name)
    except NoTarget as exc:
        pytest.skip(str(exc))


class _Worker:
    """The DSpark worker `build_dspark` makes; it counts the drafter's Gemma backbone norms when it takes the
    drafter."""

    def __init__(self, spec, mapping, use_separate_draft_kv_cache):
        self.draft_model = None
        self.gemma_norms_at_set = None

    def set_draft_model(self, draft_model):
        self.draft_model = draft_model
        self.gemma_norms_at_set = sum(n.use_gemma for n in _norms(draft_model.model).values())


@pytest.mark.cpu_only
@pytest.mark.parametrize("core", ["tp4", "tp8"])
def test_build_dspark_builds_the_backbone_norms_plain(monkeypatch, core):
    """The TP4 and TP8 `build_dspark` build the drafter's backbone norms plain before the worker takes the drafter.
    The drafter config, the drafter build and the worker are stand-ins."""
    dspark = _core_module(f"{core}.dspark")
    model = _backbone(monkeypatch)
    drafter = _drafter(model)
    from_pretrained = SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(dspark, "is_standalone_dspark", lambda spec: True)
    monkeypatch.setattr(dspark, "ModelConfig", from_pretrained)
    monkeypatch.setattr(dspark, "external_drafter_config_kwargs", lambda *args: {})
    monkeypatch.setattr(dspark, "keep_drafter_kv_dtype", lambda draft_config: None)
    monkeypatch.setattr(dspark, "should_use_separate_draft_kv_cache", lambda spec: False)
    monkeypatch.setattr(dspark, "get_draft_model", lambda *args: drafter)
    monkeypatch.setattr(dspark, "M3DSparkWorker", _Worker)
    shell = SimpleNamespace(lm_head=None, model=None, logits_processor=None, epilogue=[])
    spec = SimpleNamespace(speculative_model="drafter", max_draft_len=7)
    config = SimpleNamespace(spec_config=spec, extra_attrs={}, mapping=None)
    _, draft, worker, _ = dspark.build_dspark(shell, config)
    assert draft is drafter and worker.draft_model is drafter
    assert worker.gemma_norms_at_set == 0
    assert not any(norm.use_gemma for norm in _norms(model).values())


class _LoadingDrafter:
    """A drafter whose `load_weights` records what it is handed, and which borrows the target's embedding and head as
    the DSpark drafter does."""

    def __init__(self):
        self.loaded = []

    def load_weights(self, weights, weight_mapper=None):
        self.loaded.append((weights, weight_mapper))

    def load_weights_from_target_model(self, target):
        self.lm_head = target.lm_head
        embed_tokens = target.model.embed_tokens
        self.draft_model_full = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed_tokens))


def _tp_loader(core: str):
    """(load(weights, mapper), the loads recorded) through the TP4 or TP8 `load_dspark_draft_weights`."""
    dspark = _core_module(f"{core}.dspark")
    drafter = _LoadingDrafter()
    shell = SimpleNamespace(
        draft_model=drafter,
        lm_head=object(),
        model=SimpleNamespace(embed_tokens=object()),
        named_parameters=lambda: iter(()),
    )

    def load(weights, mapper):
        dspark.load_dspark_draft_weights(shell, weights, mapper)

    return load, drafter.loaded


def _dep_loader(monkeypatch):
    """(load(weights, mapper), the loads recorded) through the DEP ModelCore's `load_draft_weights`, the built-in
    drafter load it calls recording instead."""
    modeling = _core_module("dep.modeling")
    loaded = []

    def builtin_load(self, weights, weight_mapper=None):
        loaded.append((weights, weight_mapper))

    monkeypatch.setattr(
        modeling.MiniMaxM3VLForConditionalGeneration, "load_draft_weights", builtin_load
    )
    core_cls = modeling.ModelingV2MiniMaxM31FlashNvfp4Sm103Dep
    core = core_cls.__new__(core_cls)

    def load(weights, mapper):
        core.load_draft_weights(weights, weight_mapper=mapper)

    return load, loaded


@pytest.mark.cpu_only
@pytest.mark.parametrize("core", ["tp4", "tp8", "dep"])
def test_the_model_cores_load_the_folded_checkpoint(monkeypatch, core):
    """The TP4 and TP8 `load_dspark_draft_weights` and the DEP ModelCore's `load_draft_weights` hand the drafter's
    loader the checkpoint with ``1 + weight`` in each backbone norm's tensor, every other tensor as given and in the
    checkpoint's order, and the weight mapper they were given."""
    load, loaded = _dep_loader(monkeypatch) if core == "dep" else _tp_loader(core)
    weights, mapper = _checkpoint(), object()
    load(weights, mapper)
    [(handed, handed_mapper)] = loaded
    assert handed_mapper is mapper
    assert list(handed) == list(weights)
    for name, value in weights.items():
        if name.endswith(BACKBONE_NORMS):
            assert _same_bits(handed[name], value + 1.0), name
        else:
            assert handed[name] is value, name
