# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP target's attention-DP T path (``t_path.py``) on the host only (no device, no build).

``t_path.py`` and the TEP target modules it reads are loaded from their files: the draft
head (``kernels/draft_head/head.py``, ``logit_transform.py``), the split sampler
(``kernels/split_sampler/target_head.py``), ``rs_common.py``, ``levers.py``, ``dispatch.py``
and the ops whose torch references stand in for their kernels (``draft_shard_topk``,
``draft_topk_merge``, ``draft_path_walk``). Triton, the engine modules and the drafter class
are stand-ins. The tests pin:

* the knob: parts, ``all``, dependencies, errors; unset installs nothing and imports nothing;
* the forced-acceptance decision table for TEP1/4/8 and DEP4/8/16 at sm107 / sm103 under the
  rejection-sampler knob states, keyed on the attention TP size (DEP8 differs from a
  ``tp_size`` key), the route each deployment's verify takes, the spec-config switch, and the
  refusal of a process switched off by a ``tp_size``-keyed call;
* the virtual-shard key layout (one launch, reordered) equals four shard calls concatenated;
* the virtual-shard lattice equals ``torch.topk`` over the drafter's transformed FP32 logits
  (ids and values bit for bit) on random and tie-heavy logits at 24 requests, with and
  without a logit transform, and the greedy drafts equal the built-in walk's on that lattice;
* the draft head install: refusals, the worker / processor / deferring transform it puts in
  place, the TEP refinement and deferral working on it, idempotence; the sampled walk's
  routing and its draft distributions;
* the world-1 split sampler install: refusals (no attention DP, a sharded or FP32 head), the
  re-classed processor and worker composed over the draft head's worker, the wide row cap;
* the entry: agreement over the ranks, install order, the forced-state refusal.
"""

from __future__ import annotations

import enum
import functools
import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[7]
_FAMILY = _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
_TEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
_DEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
_V2 = "tensorrt_llm._torch._experimental.modeling_v2"
_TEP = "_t_path_tep_under_test"
_DEP = "_t_path_dep_under_test"
_FORCE_ENV = "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"
_KNOB = "MUSESPARK_OPEN_DEP_T_PATH"

VOCAB = 202048
HIDDEN = 64
RANK_DIM = 32
TOP_K = 16


# --------------------------------------------------------------------------
# Stand-ins
# --------------------------------------------------------------------------
def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _package(name: str, path: Path) -> types.ModuleType:
    package = types.ModuleType(name)
    package.__path__ = [str(path)]
    return package


class _Log:
    def __init__(self) -> None:
        self.records: list = []

    def _add(self, kind, message) -> None:
        self.records.append((kind, str(message)))

    def info(self, message, *args, **kwargs) -> None:
        self._add("info", message)

    def warning(self, message, *args, **kwargs) -> None:
        self._add("warning", message)

    def warning_once(self, message, *args, **kwargs) -> None:
        self._add("warning", message)

    def debug(self, message, *args, **kwargs) -> None:
        self._add("debug", message)

    def error(self, message, *args, **kwargs) -> None:
        self._add("error", message)


LOG = _Log()


class _World:
    """``Distributed.get(mapping)``: every other rank's item is ``others(item)``."""

    others = None

    def tp_allgather(self, item, small_payload: bool = False):
        others = _World.others or (lambda x: x)
        return [item] + [others(item) for _ in range(self.size - 1)]


class _Distributed:
    @staticmethod
    def get(mapping):
        world = _World()
        world.size = int(getattr(mapping, "tp_size", 1) or 1)
        return world


def _triton():
    def jit(fn=None, **kwargs):
        return fn if fn is not None else (lambda f: f)

    language = _module("triton.language", constexpr=lambda value=None: value)
    language.__getattr__ = lambda name: object()
    extra = _module("triton.language.extra", libdevice=object())
    triton = _module(
        "triton",
        jit=jit,
        cdiv=lambda a, b: -(-a // b),
        next_power_of_2=lambda n: 1 << max(0, int(n) - 1).bit_length(),
        language=language,
    )
    return triton, language, extra


class TensorParallelMode(enum.Enum):
    COLUMN = "column"
    ROW = "row"


class Linear(nn.Module):
    """An LM head as an attention-DP model builds it: no tensor-parallel mode, a group of one."""

    def __init__(self, in_features, out_features, tp_size=1, dtype=torch.bfloat16, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(
            (torch.randn(out_features, in_features, generator=g) * 0.5).to(dtype),
            requires_grad=False,
        )
        self.bias = None
        self.tp_mode = None
        self.tp_size = tp_size
        self.out_features = out_features
        self.padding_size = 0
        self.lora = None
        self.gather_output = True
        self.gather_output_sizes = None

    def apply_linear(self, x, bias, *args):
        return x @ self.weight.t()

    def forward(self, x):
        return self.apply_linear(x, self.bias)


class LogitsProcessor(nn.Module):
    def forward(self, hidden_states, lm_head, attn_metadata, return_context_logits=False):
        return lm_head(hidden_states).float()


class MuseSparkOpenLogitsProcessor(LogitsProcessor):
    def __init__(self, logit_multiplier=1.0, soft_cap=30.0):
        super().__init__()
        self.logit_multiplier = logit_multiplier
        self.soft_cap = soft_cap


class SpecWorkerBase(nn.Module):
    def _rng_state_per_request(self, *args, **kwargs):
        return None, None

    def _sample_from_logits_with_probs(self, *args, **kwargs):
        raise NotImplementedError


class DFlashWorker(SpecWorkerBase):
    """The built-in worker's methods the head paths call, recording the built-in ones."""

    def __init__(self, mapping):
        super().__init__()
        self.mapping = mapping
        self._d2t = None
        self.guided_decoder = None
        self.calls: list = []

    def forward(self, *args, **kwargs):
        return None

    def _draft_slot_ids(self, draft_model, num_gens, block_size, num_draft_tokens):
        return torch.arange(num_gens * num_draft_tokens)

    def _refine_block_logits(self, draft_model, gen_logits, inputs, spec_metadata):
        return gen_logits

    def _apply_dflash2_selector(self, draft_model, gen_logits, hidden, anchors, spec_metadata):
        self.calls.append(("built-in selector", gen_logits.dtype))
        return gen_logits

    def _sample_dflash2_block(self, draft_model, gen_logits, hidden, anchors, spec, nc, bs):
        self.calls.append(("built-in sampled walk", gen_logits.dtype))
        return "built-in", gen_logits.shape[-1]

    def sample_draft_tokens(self, logits, spec_metadata, batch_size, **kwargs):
        return logits.argmax(-1).to(torch.int32)

    def write_context_onehot_draft_probs(self, *args, **kwargs):
        return None

    def _execute_guided_decoder_if_present(self, logits):
        return None

    def _accept_draft_tokens(self, *args, **kwargs):
        return None

    def _sample_tokens_for_batch(self, *args, **kwargs):
        return None

    def _reshape_logits_for_accept(self, *args, **kwargs):
        return None

    def _apply_occurrence_penalties(self, logits, *args, **kwargs):
        return logits


class DFlashForCausalLM(nn.Module):
    """The drafter class: ``apply_draft_logit_transform`` as the built-in computes it."""

    def apply_draft_logit_transform(self, logits):
        if self.logit_multiplier == 1.0 and self.logit_softcap is None:
            return logits
        x = logits.float() * self.logit_multiplier
        return torch.tanh(x / self.logit_softcap) * self.logit_softcap

    def sample_candidate_path(self, *args, **kwargs):
        raise NotImplementedError


def stable_topk(x, k, dim=-1):
    """``torch.topk``'s order on CUDA, the one the merge reproduces: torch's FP32 radix key
    descending (sign-flipped bits, NaN canonical and on top, -0.0 below +0.0), ties to the
    lower index. CPU ``torch.topk`` leaves tied elements in an unspecified order."""
    x32 = x.float()
    bits = torch.where(x32.isnan(), torch.full_like(x32, float("nan")), x32).view(torch.int32)
    bits = bits.to(torch.int64) & 0xFFFFFFFF
    key = torch.where(bits >= 0x80000000, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
    _, ids = torch.sort(key, dim=dim, descending=True, stable=True)
    ids = ids.narrow(dim, 0, k)
    return x.gather(dim, ids), ids


class _TorchWithStableTopk:
    """``torch`` for the merge reference's module, with ``stable_topk`` as its ``topk``."""

    topk = staticmethod(stable_topk)

    def __getattr__(self, name):
        return getattr(torch, name)


def _force_count() -> float:
    value = os.environ.get(_FORCE_ENV, "").strip()
    return float(value) if value else 0.0


def _stubs() -> dict:
    triton, language, extra = _triton()
    op_spec = importlib.util.spec_from_file_location(
        f"{_V2}.catalog._op", _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/catalog/_op.py"
    )
    op = importlib.util.module_from_spec(op_spec)
    saved = sys.modules.get(op_spec.name)
    sys.modules[op_spec.name] = op  # dataclasses read their module while the file runs
    try:
        op_spec.loader.exec_module(op)
    finally:
        if saved is None:
            sys.modules.pop(op_spec.name, None)
        else:
            sys.modules[op_spec.name] = saved
    low_m_gemm = _module("low_m_gemm", LOW_M_GEMM_ACTIVE=False, _DISPATCHER=None)
    return {
        "triton": triton,
        "triton.language": language,
        "triton.language.extra": extra,
        "tensorrt_llm.logger": _module("logger", logger=LOG),
        "tensorrt_llm.mapping": _module("mapping", Mapping=type("Mapping", (), {})),
        f"{_V2}._router_index": _module(
            "_router_index",
            ModelingV2Mode=enum.Enum("ModelingV2Mode", {"OFF": "off", "AUTO": "auto"}),
            NoTarget=type("NoTarget", (Exception,), {}),
        ),
        f"{_V2}.catalog._op": op,
        "tensorrt_llm._torch.distributed": _module(
            "distributed", allgather=lambda *a, **k: (_ for _ in ()).throw(AssertionError("gather"))
        ),
        "tensorrt_llm._torch.distributed.communicator": _module(
            "communicator", Distributed=_Distributed
        ),
        "tensorrt_llm._torch.modules.linear": _module(
            "linear", Linear=Linear, TensorParallelMode=TensorParallelMode
        ),
        "tensorrt_llm._torch.modules.logits_processor": _module(
            "logits_processor", LogitsProcessor=LogitsProcessor
        ),
        "tensorrt_llm._torch.modules.low_m_gemm": low_m_gemm,
        # ``from tensorrt_llm._torch.modules import low_m_gemm`` reads the package attribute.
        "tensorrt_llm._torch.modules": _module("modules", low_m_gemm=low_m_gemm),
        "tensorrt_llm._torch.modules.logit_soft_cap": _module(
            "logit_soft_cap",
            soft_capped_logits=lambda x, m, c, out=None: torch.tanh(x.float() * m / c) * c,
        ),
        "tensorrt_llm._torch.speculative.compact_draft_probs": _module(
            "compact_draft_probs", mark_private_verify_logits=lambda x: x
        ),
        "tensorrt_llm._torch.speculative.dflash": _module("dflash", DFlashWorker=DFlashWorker),
        "tensorrt_llm._torch.speculative.interface": _module(
            "interface",
            _RNG_SLOT_SPAN=32,
            SpecWorkerBase=SpecWorkerBase,
            get_force_num_accepted_tokens_float=_force_count,
        ),
        "tensorrt_llm._torch.models.modeling_dflash": _module(
            "modeling_dflash", DFlashForCausalLM=DFlashForCausalLM
        ),
        "tensorrt_llm._torch.models.modeling_musespark_open": _module(
            "modeling_musespark_open", MuseSparkOpenLogitsProcessor=MuseSparkOpenLogitsProcessor
        ),
        _TEP: _package(_TEP, _TEP_DIR),
        f"{_TEP}.ops": _package(f"{_TEP}.ops", _TEP_DIR / "ops"),
        f"{_TEP}.ops.spec": _package(f"{_TEP}.ops.spec", _TEP_DIR / "ops/spec"),
        f"{_TEP}.kernels": _package(f"{_TEP}.kernels", _TEP_DIR / "kernels"),
        f"{_TEP}.kernels.draft_head": _package(
            f"{_TEP}.kernels.draft_head", _TEP_DIR / "kernels/draft_head"
        ),
        f"{_TEP}.kernels.split_sampler": _package(
            f"{_TEP}.kernels.split_sampler", _TEP_DIR / "kernels/split_sampler"
        ),
        f"{_TEP}.kernels.rs_sampler": _package(
            f"{_TEP}.kernels.rs_sampler", _TEP_DIR / "kernels/rs_sampler"
        ),
        f"{_TEP}.kernels.pv_logits": _package(
            f"{_TEP}.kernels.pv_logits", _TEP_DIR / "kernels/pv_logits"
        ),
        _DEP: _package(_DEP, _DEP_DIR),
        f"{_DEP}._tep": _module("_tep", TEP_PACKAGE=_TEP),
    }


class _Loaded(types.SimpleNamespace):
    pass


@pytest.fixture(scope="module")
def L():
    """The modules under test, with the stand-ins in ``sys.modules`` for the module's tests."""
    stubs = _stubs()
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    added = []
    try:
        before = set(sys.modules)
        loaded = _Loaded(
            t_path=importlib.import_module(f"{_DEP}.t_path"),
            head=importlib.import_module(f"{_TEP}.kernels.draft_head.head"),
            transform=importlib.import_module(f"{_TEP}.kernels.draft_head.logit_transform"),
            target_head=importlib.import_module(f"{_TEP}.kernels.split_sampler.target_head"),
            rs_common=importlib.import_module(f"{_TEP}.kernels.rs_sampler.rs_common"),
            levers=importlib.import_module(f"{_TEP}.levers"),
            shard_topk=importlib.import_module(f"{_TEP}.ops.spec.draft_shard_topk"),
            merge=importlib.import_module(f"{_TEP}.ops.spec.draft_topk_merge"),
            walk=importlib.import_module(f"{_TEP}.ops.spec.draft_path_walk"),
        )
        added = sorted(set(sys.modules) - before)
        loaded.ref_shard_topk = loaded.shard_topk.DraftShardTopK().reference
        loaded.ref_merge = loaded.merge.DraftTopKMerge().reference
        loaded.ref_walk = loaded.walk.DraftPathWalk().reference
        head = loaded.head
        # The kernels' torch references in place of the Triton / CUDA launches.
        head.draft_shard_topk = loaded.ref_shard_topk
        head.draft_topk_merge = loaded.ref_merge
        head.draft_path_walk = loaded.ref_walk
        loaded.merge.torch = _TorchWithStableTopk()
        yield loaded
    finally:
        for name in added:
            sys.modules.pop(name, None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def mapping(tp: int, adp: bool, rank: int = 0):
    return types.SimpleNamespace(tp_size=tp, tp_rank=rank, enable_attention_dp=adp)


LAYOUTS = {
    "TEP1": (1, False),
    "TEP4": (4, False),
    "TEP8": (8, False),
    "DEP4": (4, True),
    "DEP8": (8, True),
    "DEP16": (16, True),
}


# --------------------------------------------------------------------------
# The knob
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value, parts",
    [
        (None, ()),
        ("", ()),
        ("  ", ()),
        ("all", ("draft_head", "draft_head_sampled", "split_sampler")),
        ("ALL", ("draft_head", "draft_head_sampled", "split_sampler")),
        ("split_sampler", ("split_sampler",)),
        ("draft_head", ("draft_head",)),
        ("split_sampler, draft_head", ("draft_head", "split_sampler")),
        ("draft_head_sampled,draft_head", ("draft_head", "draft_head_sampled")),
    ],
)
def test_the_knob_selects_parts_in_install_order(L, value, parts):
    env = {} if value is None else {_KNOB: value}
    assert L.t_path.selected_parts(env) == parts


@pytest.mark.parametrize("value", ["draft_head_sampled", "split", "on", "1", "draft_head,rs"])
def test_the_knob_refuses_unknown_parts_and_missing_dependencies(L, value):
    with pytest.raises(ValueError, match=_KNOB):
        L.t_path.selected_parts({_KNOB: value})


def test_unset_knob_installs_nothing_and_imports_nothing(L, monkeypatch):
    def forbidden(name):
        raise AssertionError(f"imported {name}")

    monkeypatch.setattr(L.t_path, "tep", forbidden)
    shell = types.SimpleNamespace(llm=object())
    assert L.t_path.install(shell, environ={}) == ()
    assert L.t_path.install(shell, environ={_KNOB: ""}) == ()


def test_the_declared_tep_modules_only(L):
    with pytest.raises(KeyError):
        L.t_path.tep("kernels.megakernel.serving")
    assert L.t_path.tep("kernels.draft_head.head") is L.head


# --------------------------------------------------------------------------
# Forced acceptance, keyed on the attention TP size
# --------------------------------------------------------------------------
_SNAPSHOTS = {
    "unset": {},
    "rs off": {"MUSESPARK_OPEN_LEVER_REJECTION_SAMPLER": "off"},
    "rs on": {"MUSESPARK_OPEN_LEVER_REJECTION_SAMPLER": "on"},
    "baseline": {"MUSESPARK_OPEN_LEVER__DEFAULT": "baseline"},
}


@pytest.mark.parametrize("snapshot", sorted(_SNAPSHOTS))
@pytest.mark.parametrize("sm", [107, 103])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_forced_policy_decision_table(L, layout, sm, snapshot):
    tp, adp = LAYOUTS[layout]
    m = mapping(tp, adp)
    env = _SNAPSHOTS[snapshot]
    lever_on = snapshot in ("unset", "rs on")
    expected = sm == 107 and layout == "TEP8" and lever_on
    assert L.t_path.attention_tp(m) == (1 if adp else tp)
    assert L.t_path.forced_policy_applies(sm, m, env) is expected
    # The tp_size key the TEP route uses differs exactly at DEP8 (tp_size 8 under attention DP).
    by_tp_size = L.rs_common.policy_applies(sm, tp, env)
    assert by_tp_size == (expected or (sm == 107 and layout == "DEP8" and lever_on))


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_the_verify_route_of_each_deployment(L, layout, monkeypatch):
    for name in _SNAPSHOTS["rs off"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("MUSESPARK_OPEN_LEVER__DEFAULT", raising=False)
    m = mapping(*LAYOUTS[layout])
    assert L.t_path.rejection_route(107, m, forced=True, wanted=False) == "off"
    assert L.t_path.rejection_route(107, m, forced=False, wanted=True) == "engine"
    expected = "inert" if layout == "TEP8" else "engine"
    assert L.t_path.rejection_route(107, m, forced=True, wanted=True) == expected


@pytest.fixture
def forced(L, monkeypatch):
    monkeypatch.setenv(_FORCE_ENV, "3.05")
    monkeypatch.delenv("MUSESPARK_OPEN_LEVER_REJECTION_SAMPLER", raising=False)
    monkeypatch.delenv("MUSESPARK_OPEN_LEVER__DEFAULT", raising=False)
    monkeypatch.setattr(L.rs_common, "FORCED_INERT", None)
    yield
    L.rs_common.FORCED_INERT = None


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_the_spec_config_switch_under_forced_acceptance(L, forced, layout):
    spec = types.SimpleNamespace(use_rejection_sampling=True)
    L.t_path.apply_forced_policy_to_spec_config(spec, 107, mapping(*LAYOUTS[layout]))
    assert spec.use_rejection_sampling is (layout != "TEP8")


def test_a_process_switched_off_by_tp_size_is_refused_on_a_dep_rank(L, forced):
    spec = types.SimpleNamespace(use_rejection_sampling=True)
    # The TEP route's call with mapping.tp_size on a DEP8 mapping switches it off.
    L.rs_common.apply_forced_policy_to_spec_config(spec, 107, 8)
    assert spec.use_rejection_sampling is False
    reason = L.t_path.forced_state_reason(107, mapping(8, True))
    assert reason is not None and "tp_size 8" in reason
    assert L.t_path.forced_state_reason(107, mapping(8, False)) is None


def test_no_forced_state_no_refusal(L, forced):
    for layout in LAYOUTS:
        assert L.t_path.forced_state_reason(107, mapping(*LAYOUTS[layout])) is None


# --------------------------------------------------------------------------
# The draft head on virtual vocabulary shards
# --------------------------------------------------------------------------
class Selector(nn.Module):
    def __init__(self, vocab=VOCAB, seed=1):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.top_k = TOP_K
        self.hidden_projection = nn.Linear(HIDDEN, RANK_DIM, bias=False).to(torch.bfloat16)
        with torch.no_grad():
            self.hidden_projection.weight.copy_(torch.randn(RANK_DIM, HIDDEN, generator=g) * 0.1)
        self.predecessor_codebook = (torch.randn(vocab, RANK_DIM, generator=g) * 0.3).to(
            torch.bfloat16
        )
        self.successor_codebook = (torch.randn(vocab, RANK_DIM, generator=g) * 0.3).to(
            torch.bfloat16
        )


class Drafter(DFlashForCausalLM):
    def __init__(self, multiplier=0.5, softcap=12.0, vocab=VOCAB):
        super().__init__()
        self.logit_multiplier = multiplier
        self.logit_softcap = softcap
        self.candidate_selector = Selector(vocab)
        self.lm_head = Linear(HIDDEN, vocab, seed=2)
        self.logits_processor = LogitsProcessor()


def _logits(requests, positions, vocab=VOCAB, seed=3, ties=False):
    g = torch.Generator().manual_seed(seed)
    if ties:
        # A coarse grid: thousands of exact ties at every rank of the top-k.
        x = torch.randint(0, 12, (requests, positions, vocab), generator=g).float() * 0.5 - 2.0
        x[..., ::997] = 4.0
    else:
        x = torch.randn(requests, positions, vocab, generator=g) * 3.0
    return x.to(torch.bfloat16)


def test_virtual_shard_keys_are_four_shard_calls_concatenated(L):
    flat = _logits(3, 7).reshape(21, VOCAB)
    shard = VOCAB // 4
    got = L.t_path.virtual_shard_keys(flat, 4, TOP_K, L.ref_shard_topk, {})
    want = torch.cat(
        [L.ref_shard_topk(flat[:, r * shard : (r + 1) * shard], TOP_K) for r in range(4)], dim=0
    )
    assert got.dtype == torch.int32 and torch.equal(got, want)


def test_virtual_shard_keys_refuse_an_uneven_split(L):
    with pytest.raises(ValueError, match="does not split"):
        L.t_path.virtual_shard_keys(torch.zeros(2, 10, dtype=torch.bfloat16), 4, 4, None, {})


def _builtin_lattice(selector, transformed, hidden, anchors):
    """The built-in selector's inputs: ``torch.topk`` of the FP32 logits and the codebook terms."""
    unary, ids = stable_topk(transformed, selector.top_k, dim=-1)
    gate = selector.hidden_projection(hidden.to(torch.bfloat16))
    successors = selector.successor_codebook[ids].float()
    predecessor_ids = torch.cat(
        (anchors.long()[:, None, None].expand(-1, 1, selector.top_k), ids[:, :-1]), dim=1
    )
    predecessors = selector.predecessor_codebook[predecessor_ids].float() * gate.float()[:, :, None]
    edges = torch.einsum("blpr,blcr->blpc", predecessors, successors)
    return edges, unary, ids


@pytest.mark.parametrize("ties", [False, True], ids=["random", "ties"])
@pytest.mark.parametrize("with_transform", [True, False], ids=["transform", "no-transform"])
def test_the_virtual_shard_lattice_is_torch_topk_of_the_transformed_logits(L, ties, with_transform):
    requests, positions = 24, 7
    drafter = Drafter(**({} if with_transform else {"multiplier": 1.0, "softcap": None}))
    transform = L.transform.build(drafter, torch.device("cpu"))
    assert (transform is not None) is with_transform
    if transform is not None:
        assert L.transform.unsupported_reason(transform, VOCAB // 4) is None
    logits = _logits(requests, positions, ties=ties)
    g = torch.Generator().manual_seed(7)
    hidden = torch.randn(requests, positions, HIDDEN, generator=g).to(torch.bfloat16)
    anchors = torch.randint(0, VOCAB, (requests,), generator=g)
    selector = drafter.candidate_selector
    edges, unary, ids = L.t_path.virtual_shard_lattice(
        logits, hidden, anchors, selector, 4, transform=transform
    )
    transformed = drafter.apply_draft_logit_transform(logits) if with_transform else logits.float()
    ref_edges, ref_unary, ref_ids = _builtin_lattice(selector, transformed, hidden, anchors)
    assert torch.equal(ids, ref_ids)
    assert L.transform.same_bits(unary, ref_unary)
    assert torch.equal(edges, ref_edges)
    # The greedy drafts: the built-in walk on the built-in lattice.
    assert torch.equal(L.ref_walk(edges, unary, ids), L.ref_walk(ref_edges, ref_unary, ref_ids))


def test_the_install_probe_passes_on_the_tep_tie_probes(L):
    drafter = Drafter()
    transform = L.transform.build(drafter, torch.device("cpu"))
    selector = drafter.candidate_selector
    assert L.t_path.tie_order_reason(selector, 4, transform=transform, topk=stable_topk) is None
    assert L.t_path.tie_order_reason(selector, 4, transform=None, topk=stable_topk) is None


def test_the_install_probe_reports_a_different_tie_order(L):
    def reversed_ties(x, k, dim=-1):
        # The top-k of the reversed vocabulary: ties go to the higher id.
        values, ids = stable_topk(x.flip(-1), k, dim=dim)
        return values, x.shape[-1] - 1 - ids

    reason = L.t_path.tie_order_reason(Drafter().candidate_selector, 4, topk=reversed_ties)
    assert reason is not None and "orders top-k ties differently" in reason


@pytest.mark.parametrize("with_transform", [True, False], ids=["transform", "no-transform"])
def test_the_install_probes_cover_narrow_and_wide_steps(L, with_transform):
    drafter = Drafter()
    transform = L.transform.build(drafter, torch.device("cpu")) if with_transform else None
    probes = L.t_path.tie_order_probes(L.head, VOCAB, VOCAB // 4, transform, torch.device("cpu"))
    rows = {probe.shape[0] for probe in probes}
    assert L.head.PROBE_ROWS in rows and L.head.WIDE_PROBE_ROWS in rows


def test_the_install_probe_reports_a_tie_order_that_differs_only_on_wide_steps(L):
    def reversed_ties_when_wide(x, k, dim=-1):
        # torch.topk's other path above 20 rows, here with ties going to the higher id.
        if x.shape[-2] <= 20:
            return stable_topk(x, k, dim=dim)
        values, ids = stable_topk(x.flip(-1), k, dim=dim)
        return values, x.shape[-1] - 1 - ids

    reason = L.t_path.tie_order_reason(
        Drafter().candidate_selector, 4, transform=None, topk=reversed_ties_when_wide
    )
    assert reason is not None and "orders top-k ties differently" in reason


def _no_probe(selector, world, transform=None):
    return None


def _llm(adp=True, tp=8, drafter=None, worker=None):
    m = mapping(tp, adp)
    drafter = Drafter() if drafter is None else drafter
    llm = nn.Module()
    llm.draft_model = drafter
    llm.spec_worker = DFlashWorker(m) if worker is None else worker
    llm.lm_head = Linear(HIDDEN, VOCAB, seed=4)
    llm.logits_processor = MuseSparkOpenLogitsProcessor(1.0, 30.0)
    llm.model = types.SimpleNamespace(model_config=types.SimpleNamespace(mapping=m))
    return llm, m


@pytest.mark.parametrize(
    "case, match",
    [
        ("no adp", "attention data parallelism"),
        ("sharded head", "unsharded"),
        ("sharded column head", "unsharded"),
        ("row head", "unsharded"),
        ("fp32 head", "unsharded"),
        ("no selector", "no DFlash 2 drafter"),
        ("other worker", "not the built-in DFlashWorker"),
        ("odd top_k", "power of two"),
    ],
)
def test_the_draft_head_refuses(L, case, match):
    llm, m = _llm(adp=case != "no adp")
    drafter = llm.draft_model
    if case == "sharded head":
        drafter.lm_head.tp_size = 4
    elif case == "sharded column head":
        drafter.lm_head.tp_mode = TensorParallelMode.COLUMN
        drafter.lm_head.tp_size = 4
    elif case == "row head":
        drafter.lm_head.tp_mode = TensorParallelMode.ROW
    elif case == "fp32 head":
        drafter.lm_head.weight.data = drafter.lm_head.weight.data.float()
    elif case == "no selector":
        del drafter.candidate_selector
    elif case == "other worker":
        llm.spec_worker = type("OtherWorker", (DFlashWorker,), {})(m)
    elif case == "odd top_k":
        drafter.candidate_selector.top_k = 12
    before = (type(llm.spec_worker), type(drafter.logits_processor))
    with pytest.raises(ValueError, match=match):
        L.t_path.install_draft_head(llm, m, probe=_no_probe)
    assert (type(llm.spec_worker), type(drafter.logits_processor)) == before
    assert L.head.TRANSFORM_METHOD not in vars(drafter)


def test_the_draft_head_refuses_when_a_rank_disagrees(L):
    llm, m = _llm()
    _World.others = (
        lambda item: "some other rank's reason" if isinstance(item, (str, type(None))) else item
    )
    try:
        with pytest.raises(ValueError, match="cannot run here"):
            L.t_path.install_draft_head(llm, m, probe=_no_probe)
    finally:
        _World.others = None
    assert type(llm.spec_worker) is DFlashWorker


def _installed(L, sampled=False):
    llm, m = _llm()
    probe = functools.partial(L.t_path.tie_order_reason, topk=stable_topk)
    assert L.t_path.install_draft_head(llm, m, probe=probe) is True
    if sampled:
        L.head.head_sampler.load_library_agreed = lambda mapping: "stub-library"
        saved = (L.head.head_sampler.LIBRARY_NAME, L.head.SAMPLED_OP)
        L.head.head_sampler.LIBRARY_NAME, L.head.SAMPLED_OP = "aten", "add"
        try:
            assert L.t_path.install_draft_head_sampled(llm, m) is True
        finally:
            L.head.head_sampler.LIBRARY_NAME, L.head.SAMPLED_OP = saved
    return llm, m


def test_the_draft_head_install_puts_the_world1_classes_in_place(L):
    llm, m = _installed(L)
    processor_cls, worker_cls = L.t_path.world1_classes()
    worker, drafter = llm.spec_worker, llm.draft_model
    assert type(worker) is worker_cls
    assert isinstance(worker, L.head.ShardedDraftHeadDFlashWorker)
    assert type(drafter.logits_processor) is processor_cls
    assert isinstance(drafter.logits_processor, L.head.ShardDraftLogitsProcessor)
    assert isinstance(vars(drafter)[L.head.TRANSFORM_METHOD], L.head._DeferredTransform)
    assert L.head._defers_transform(worker_cls)
    # Idempotent: a second install changes nothing.
    processor = drafter.logits_processor
    assert L.t_path.install_draft_head(llm, m, probe=_no_probe) is True
    assert drafter.logits_processor is processor and type(worker) is worker_cls


def _spec(sampled=False, fused=True, requests=24, compact=None, draft_probs=None):
    return types.SimpleNamespace(
        wants_advanced_draft_sampling=sampled,
        advanced_sampling_mode=types.SimpleNamespace(is_fused=fused),
        draft_probs=draft_probs,
        compact_draft_probs=compact,
        draft_probs_last_dim=0,
        batch_slot_ids=torch.arange(requests) + 3,
        request_temperatures=torch.ones(requests),
        request_top_ks=torch.zeros(requests, dtype=torch.int32),
        request_top_ps=torch.ones(requests),
        request_min_ps=torch.zeros(requests),
        request_seeds=torch.arange(requests),
        request_offsets=torch.zeros(requests, dtype=torch.int64),
        rng_draft_slot=lambda step: 5 + step,
    )


def _draft_step(llm, requests=24, positions=7, seed=11):
    """The built-in forward's calls up to the selector: the processor and the transform."""
    drafter = llm.draft_model
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(requests * positions, HIDDEN, generator=g).to(torch.bfloat16)
    out = drafter.logits_processor(hidden, drafter.lm_head, None, True)
    transformed = drafter.apply_draft_logit_transform(out)
    return hidden, out, transformed


def test_the_greedy_step_drafts_the_built_in_tokens(L):
    llm, m = _installed(L)
    drafter, worker = llm.draft_model, llm.spec_worker
    hidden, out, deferred = _draft_step(llm)
    assert out.dtype == torch.bfloat16 and deferred is out  # the transform was deferred
    spec = _spec()
    gen = worker._refine_block_logits(drafter, deferred.reshape(24, 7, VOCAB), {}, spec)
    assert gen.dtype == torch.bfloat16 and worker.__dict__[L.head.OWED_ATTR]
    anchors = torch.arange(24) * 101
    block_hidden = hidden.reshape(24, 7, HIDDEN)
    stand_in = worker._apply_dflash2_selector(drafter, gen, block_hidden, anchors, spec)
    tokens = worker.sample_draft_tokens(stand_in, spec, 24)
    assert not worker.__dict__[L.head.OWED_ATTR] and worker.calls == []
    # The built-in: FP32 logits, the drafter's transform, torch.topk, the walk.
    builtin = drafter.apply_draft_logit_transform(drafter.lm_head(hidden).float()).reshape(
        24, 7, VOCAB
    )
    ref = L.ref_walk(*_builtin_lattice(drafter.candidate_selector, builtin, block_hidden, anchors))
    assert torch.equal(tokens, ref)


def test_a_step_it_does_not_take_gets_the_built_in_fp32_path(L):
    llm, m = _installed(L)
    drafter, worker = llm.draft_model, llm.spec_worker
    hidden, out, deferred = _draft_step(llm, requests=2)
    spec = _spec(sampled=True, requests=2)  # sampled drafts without draft_head_sampled
    gen = worker._refine_block_logits(drafter, deferred.reshape(2, 7, VOCAB), {}, spec)
    assert gen.dtype == torch.float32  # transformed for the built-in path
    result = worker._sample_dflash2_block(
        drafter, gen, hidden.reshape(2, 7, HIDDEN), torch.zeros(2), spec, 0, 2
    )
    assert result == ("built-in", VOCAB)
    assert worker.calls == [("built-in sampled walk", torch.float32)]
    # A d2t map: the built-in selector, on FP32 logits.
    worker._d2t = torch.zeros(1)
    worker._apply_dflash2_selector(
        drafter,
        deferred.reshape(2, 7, VOCAB),
        hidden.reshape(2, 7, HIDDEN),
        torch.zeros(2),
        _spec(requests=2),
    )
    assert worker.calls[-1] == ("built-in selector", torch.float32)


class _Compact:
    def __init__(self):
        self.rows = []

    def write_rows(self, slots, ids, proposal, vocab):
        self.rows.append((slots.clone(), ids.clone(), proposal.clone(), vocab))


def test_the_sampled_step_walks_the_lattice_in_one_launch(L, monkeypatch):
    llm, m = _installed(L, sampled=True)
    drafter, worker = llm.draft_model, llm.spec_worker
    calls = []

    def draft_path_sample(
        edges,
        unary,
        ids,
        temps,
        top_ks,
        top_ps,
        min_ps,
        seeds,
        offsets,
        slot_base,
        slot_span,
        draft_probs,
        slots,
    ):
        calls.append(
            (
                edges.shape,
                unary.shape,
                ids.shape,
                temps.shape[0],
                slot_base,
                slot_span,
                draft_probs is None,
                None if slots is None else slots.tolist(),
            )
        )
        return ids[..., 0].to(torch.int32), torch.full(unary.shape, 1.0 / TOP_K)

    monkeypatch.setattr(L.head, "draft_path_sample", draft_path_sample)
    requests, contexts = 5, 2
    hidden, out, deferred = _draft_step(llm, requests=requests - contexts)
    compact = _Compact()
    spec = _spec(sampled=True, requests=requests, compact=compact)
    gen = worker._refine_block_logits(
        drafter, deferred.reshape(requests - contexts, 7, VOCAB), {}, spec
    )
    assert gen.dtype == torch.bfloat16
    tokens, vocab = worker._sample_dflash2_block(
        drafter,
        gen,
        hidden.reshape(requests - contexts, 7, HIDDEN),
        torch.zeros(requests - contexts),
        spec,
        contexts,
        requests,
    )
    assert vocab == VOCAB and tokens.shape == (requests - contexts, 7)
    assert calls == [((3, 7, TOP_K, TOP_K), (3, 7, TOP_K), (3, 7, TOP_K), 3, 5, 32, True, None)]
    ((slots, ids, proposal, written_vocab),) = compact.rows
    assert slots.tolist() == [5, 6, 7] and written_vocab == VOCAB
    assert spec.draft_probs_last_dim == VOCAB and worker.calls == []


def test_the_sampled_step_zeroes_and_passes_dense_draft_probs(L, monkeypatch):
    llm, m = _installed(L, sampled=True)
    drafter, worker = llm.draft_model, llm.spec_worker
    seen = {}

    def draft_path_sample(edges, unary, ids, *rest):
        seen["draft_probs"], seen["slots"] = rest[-2], rest[-1]
        return ids[..., 0].to(torch.int32), torch.zeros(unary.shape)

    monkeypatch.setattr(L.head, "draft_path_sample", draft_path_sample)
    hidden, out, deferred = _draft_step(llm, requests=2)
    dense = torch.ones(8, 7, VOCAB)
    spec = _spec(sampled=True, requests=2, draft_probs=dense)
    gen = worker._refine_block_logits(drafter, deferred.reshape(2, 7, VOCAB), {}, spec)
    worker._sample_dflash2_block(
        drafter, gen, hidden.reshape(2, 7, HIDDEN), torch.zeros(2), spec, 0, 2
    )
    assert seen["draft_probs"] is dense and seen["slots"].tolist() == [3, 4]
    assert float(dense[3:5].abs().sum()) == 0.0 and float(dense[5].sum()) == 7 * VOCAB


def test_draft_head_sampled_needs_the_draft_head_and_the_op(L):
    llm, m = _llm()
    with pytest.raises(ValueError, match="not installed"):
        L.t_path.install_draft_head_sampled(llm, m)
    llm, m = _installed(L)
    L.head.head_sampler.load_library_agreed = lambda mapping: "stub-library"
    with pytest.raises(RuntimeError, match="has no draft_path_sample op"):
        L.t_path.install_draft_head_sampled(llm, m)
    assert not llm.spec_worker.__dict__.get(L.head.SAMPLED_ATTR)


def test_the_world1_processor_passes_other_calls_to_the_built_in(L):
    llm, m = _installed(L)
    drafter = llm.draft_model
    hidden = torch.randn(3, HIDDEN).to(torch.bfloat16)
    out = drafter.logits_processor(hidden, drafter.lm_head, None, False)
    assert out.dtype == torch.float32
    assert L.head.SHARD_ATTR not in drafter.logits_processor.__dict__
    sharded = Linear(HIDDEN, VOCAB, tp_size=4)
    assert drafter.logits_processor(hidden, sharded, None, True).dtype == torch.float32


# --------------------------------------------------------------------------
# The split sampler at world 1
# --------------------------------------------------------------------------
@pytest.fixture
def no_library(L, monkeypatch):
    monkeypatch.setattr(L.target_head._hs, "load_library_agreed", lambda mapping: "stub-library")


@pytest.mark.parametrize(
    "case, match",
    [
        ("no adp", "no attention data parallelism"),
        ("sharded head", "TP4, not on one rank"),
        ("row head", "unsplit or column-parallel"),
        ("fp32 head", "unbiased BF16"),
        ("biased head", "unbiased BF16"),
        ("other processor", "target logits processor"),
        ("shared processor", "shares the target logits processor"),
    ],
)
def test_the_split_sampler_refuses(L, no_library, case, match):
    llm, m = _llm(adp=case != "no adp")
    if case == "sharded head":
        llm.lm_head.tp_size = 4
    elif case == "row head":
        llm.lm_head.tp_mode = TensorParallelMode.ROW
    elif case == "fp32 head":
        llm.lm_head.weight.data = llm.lm_head.weight.data.float()
    elif case == "biased head":
        llm.lm_head.bias = torch.zeros(VOCAB)
    elif case == "other processor":
        llm.logits_processor = LogitsProcessor()
    elif case == "shared processor":
        llm.draft_model.logits_processor = llm.logits_processor
    with pytest.raises(ValueError, match=match):
        L.t_path.install_split_sampler(llm, m)
    assert type(llm.logits_processor) in (MuseSparkOpenLogitsProcessor, LogitsProcessor)


def test_the_split_sampler_composes_over_the_draft_head(L, no_library, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    llm, m = _installed(L)
    _, world1 = L.t_path.world1_classes()
    state = L.t_path.install_split_sampler(llm, m)
    th = L.target_head
    assert type(llm.logits_processor) is th.SplitSamplerLogitsProcessor
    assert isinstance(llm.spec_worker, th.TargetHeadDFlashWorker)
    assert isinstance(llm.spec_worker, world1)
    assert L.head._defers_transform(type(llm.spec_worker))
    assert state.workspace is None and state.vp is None and state.s2 is None
    assert state.max_rows == th._hs.WIDE_MAX_ROWS
    assert L.t_path.install_split_sampler(llm, m) is state  # idempotent
    # A DEP rank's decode step of 24 requests (192 rows) is taken; context steps are not.
    meta = types.SimpleNamespace(num_contexts=0)
    rows = torch.zeros(192, HIDDEN, dtype=torch.bfloat16)
    assert state.takes(rows, meta, True)
    assert not state.takes(rows, types.SimpleNamespace(num_contexts=1), True)
    pending = llm.logits_processor(rows, llm.lm_head, meta, True)
    assert pending.dtype == torch.bfloat16 and pending.shape == (192, VOCAB)
    assert state.owns(pending)
    capped = state.materialize(pending)
    assert capped.dtype == torch.float32 and state.pending is None


# --------------------------------------------------------------------------
# The entry
# --------------------------------------------------------------------------
def test_install_all_parts_in_order(L, no_library, monkeypatch):
    llm, m = _llm()
    shell = types.SimpleNamespace(llm=llm)
    order = []
    for name in ("install_draft_head", "install_draft_head_sampled", "install_split_sampler"):
        monkeypatch.setattr(L.t_path, name, lambda llm, m, _n=name: order.append(_n))
    parts = L.t_path.install(shell, environ={_KNOB: "all"}, sm=107)
    assert parts == L.t_path.PARTS
    assert order == ["install_draft_head", "install_draft_head_sampled", "install_split_sampler"]


def test_install_refuses_ranks_that_select_differently(L, monkeypatch):
    llm, m = _llm()
    shell = types.SimpleNamespace(llm=llm)
    _World.others = lambda item: (item[0], ("split_sampler",)) if isinstance(item, tuple) else item
    try:
        with pytest.raises(ValueError, match="cannot install"):
            L.t_path.install(shell, environ={_KNOB: "draft_head"}, sm=107)
    finally:
        _World.others = None
    assert type(llm.spec_worker) is DFlashWorker


def test_install_refuses_a_tp_size_keyed_forced_state(L, forced):
    llm, m = _llm()
    L.rs_common.apply_forced_policy_to_spec_config(
        types.SimpleNamespace(use_rejection_sampling=True), 107, 8
    )
    with pytest.raises(ValueError, match="keyed on tp_size 8"):
        L.t_path.install(types.SimpleNamespace(llm=llm), environ={_KNOB: "split_sampler"}, sm=107)


@pytest.mark.parametrize("mode", [None, TensorParallelMode.COLUMN], ids=["adp_head", "column_tp1"])
def test_a_head_on_one_rank_takes_the_world1_paths_in_either_mode(L, mode):
    """The attention-DP model builds its LM head without a mapping (no tensor-parallel mode,
    a group of one); a column split over a group of one is the same head."""
    llm, m = _llm()
    llm.lm_head.tp_mode = mode
    llm.draft_model.lm_head.tp_mode = mode
    assert L.t_path.world1_head(llm.draft_model.lm_head)
    assert L.t_path.split_sampler_reason(llm, m) is None
    assert L.t_path.draft_head_reason(llm.spec_worker, llm.draft_model, m) is None
