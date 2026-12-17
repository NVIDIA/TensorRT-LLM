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
"""Tests for the PLP attention backend of VisualGen: its selection from the config, the layers
it refuses, the calls it delegates to another backend, and the tensors it hands to the kernel
launchers.

The tests marked ``cpu_only`` replace the launchers by recorders (``launches``) and run no
kernel; the others need a Blackwell GPU. The kernels themselves are covered by
test_attention_cute_dsl_plp.py and test_attention_cute_dsl_plp_fp6_fp8.py.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.visual_gen.attention.attention import Attention, QKVMode
from tensorrt_llm._torch.visual_gen.attention.backends import (
    AttentionTensorLayout,
    CuTeDSLAttention,
    create_attention,
    get_visual_gen_attention_backend,
)
from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import PlpAttention
from tensorrt_llm._torch.visual_gen.attention.backends.utils import (
    get_padding_support,
    get_quant_algorithm,
)
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp import (
    fp6_fp8,
    nvfp4,
    plp_attention_launcher,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    PlpQuantAttentionConfig,
    QuantAttentionConfig,
)

HEAD_DIM = 128
QK_DTYPES = ("nvfp4", "fp6", "fp8")
NUM_HEADS = 4
HIDDEN_SIZE = NUM_HEADS * HEAD_DIM


class _Launches:
    """The calls of the kernel launchers during a test, in order, as (name, arguments)."""

    def __init__(self) -> None:
        self.calls: list = []


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch) -> _Launches:
    """Replace the kernel launchers by recorders that run no kernel."""
    recorded = _Launches()

    def recorder(name):
        def attend(q, k, v, out):
            recorded.calls.append((name, (q, k, v, out)))

        return attend

    for module, qk_dtype in ((nvfp4, "nvfp4"), (fp6_fp8, "fp6"), (fp6_fp8, "fp8")):
        name = f"cute_dsl_fmha_plp_{qk_dtype}_fwd"
        monkeypatch.setattr(module, name, recorder(name))
    return recorded


def _require_blackwell() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for CuTe DSL kernels.")
    major, minor = torch.cuda.get_device_capability()
    if f"sm_{major}{minor}a" not in ("sm_100a", "sm_103a"):
        pytest.skip("The PLP attention kernels require a Blackwell GPU.")
    return torch.device("cuda:0")


def _recipe(qk_dtype: str, **fields) -> PlpQuantAttentionConfig:
    return PlpQuantAttentionConfig(qk_dtype=qk_dtype, **fields)


def _backend(qk_dtype: str, num_heads: int = NUM_HEADS, num_kv_heads: int | None = None):
    """A PLP layer from the factory."""
    attn = create_attention(
        backend="CUTEDSL",
        layer_idx=3,
        num_heads=num_heads,
        head_dim=HEAD_DIM,
        num_kv_heads=num_kv_heads,
        attention_config=AttentionConfig(
            backend="CUTEDSL", quant_attention_config=_recipe(qk_dtype)
        ),
    )
    assert type(attn) is PlpAttention
    return attn


def _random_qkv(
    queries: int,
    keys: int,
    num_heads: int = NUM_HEADS,
    num_kv_heads: int = NUM_HEADS,
    batch_size: int = 1,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normal Q [B, S_q, H, D] and K, V [B, S_k, H_kv, D] in bfloat16."""
    gen = torch.Generator(device=device).manual_seed(0)
    q = torch.randn((batch_size, queries, num_heads, HEAD_DIM), generator=gen, device=device)
    k = torch.randn((batch_size, keys, num_kv_heads, HEAD_DIM), generator=gen, device=device)
    v = torch.randn((batch_size, keys, num_kv_heads, HEAD_DIM), generator=gen, device=device)
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _same_memory(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two tensors are one view of one buffer: no copy and no cast lies between them."""
    return (
        a.data_ptr() == b.data_ptr()
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype == b.dtype
    )


def _model_config(recipe: PlpQuantAttentionConfig, **fields) -> DiffusionModelConfig:
    return DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            hidden_size=HIDDEN_SIZE, num_attention_heads=NUM_HEADS, attention_head_dim=HEAD_DIM
        ),
        attention=AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe),
        skip_create_weights_in_init=True,
        **fields,
    )


@pytest.mark.cpu_only
def test_plp_selection() -> None:
    """A PlpQuantAttentionConfig selects PlpAttention on CUTEDSL. No other backend and no
    sparse algorithm serves the recipe, so the selection raises for them instead of returning
    their class. The backend takes no padding of a sequence."""
    recipe = _recipe("nvfp4")
    assert get_quant_algorithm(recipe) == "plp_attention"
    assert get_visual_gen_attention_backend("CUTEDSL") is CuTeDSLAttention
    assert (
        get_visual_gen_attention_backend("cutedsl", quant_algorithm="plp_attention") is PlpAttention
    )
    for backend in ("VANILLA", "TRTLLM", "CUDNN", "FLASHINFER", "FA4"):
        with pytest.raises(ValueError, match=f"got backend '{backend}'"):
            get_visual_gen_attention_backend(backend, quant_algorithm="plp_attention")
    for sparse_algorithm in ("vsa", "sol_attn", "skip_softmax"):
        with pytest.raises(ValueError, match=f"sparse algorithm '{sparse_algorithm}'"):
            get_visual_gen_attention_backend("CUTEDSL", sparse_algorithm, "plp_attention")

    assert not PlpAttention.support_key_padding_mask()
    assert not PlpAttention.support_valid_seq_len()
    assert not PlpAttention.support_lse()
    config = AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe)
    assert get_padding_support(config) == (False, False, False)


@pytest.mark.cpu_only
@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
def test_plp_layer_construction(qk_dtype: str) -> None:
    """A layer needs a PLP config and a number of query heads that is a multiple of the K/V
    heads; any other layer raises. A layer of another head dimension than the kernels take is
    built and runs on the dense CUTEDSL kernels."""
    args = dict(
        layer_idx=0, num_heads=4, head_dim=HEAD_DIM, quant_attention_config=_recipe(qk_dtype)
    )
    attn = PlpAttention(**args)
    assert (attn.num_heads, attn.num_kv_heads, attn.head_dim) == (4, 4, HEAD_DIM)
    assert attn.preferred_layout is AttentionTensorLayout.NHD
    assert not attn.support_kv_cache()
    assert PlpAttention(**{**args, "num_kv_heads": 2}).num_kv_heads == 2

    for other in (None, QuantAttentionConfig(qk_dtype="nvfp4")):
        with pytest.raises(ValueError, match="needs a PlpQuantAttentionConfig"):
            PlpAttention(**{**args, "quant_attention_config": other})
    with pytest.raises(ValueError, match="multiple of the K/V heads, got 4 and 3 in layer 0"):
        PlpAttention(**{**args, "num_kv_heads": 3})
    with pytest.raises(ValueError, match="no sparse attention parameters"):
        PlpAttention(**args, sparse_params=object())


@pytest.mark.cpu_only
def test_plp_has_one_launcher_per_format() -> None:
    """Every Q/K format of the config names its own launcher, and a format without a kernel
    raises."""
    launchers = {qk_dtype: plp_attention_launcher(qk_dtype) for qk_dtype in QK_DTYPES}
    assert launchers == {
        "nvfp4": nvfp4.cute_dsl_fmha_plp_nvfp4_fwd,
        "fp6": fp6_fp8.cute_dsl_fmha_plp_fp6_fwd,
        "fp8": fp6_fp8.cute_dsl_fmha_plp_fp8_fwd,
    }
    with pytest.raises(ValueError, match="no kernel that stores Q and K as 'int8'"):
        plp_attention_launcher("int8")


@pytest.mark.cpu_only
@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
def test_plp_hands_the_call_to_the_launchers(launches: _Launches, qk_dtype: str) -> None:
    """A call reaches the launcher of its Q/K format, and no other, with the tensors of the
    caller, not copies, and a BF16 output of the shape of Q that the backend returns."""
    attn = _backend(qk_dtype, num_kv_heads=2)
    q, k, v = _random_qkv(6, 10, num_kv_heads=2)
    out = attn.forward(
        q,
        k,
        v,
        attention_mask=PredefinedAttentionMask.FULL,
        timestep=None,
        batch_size=1,
        seq_len=6,
        seq_len_kv=10,
    )

    assert out.shape == q.shape and out.dtype == torch.bfloat16 and out.device == q.device
    ((attend, (*operands, written)),) = launches.calls
    assert attend == f"cute_dsl_fmha_plp_{qk_dtype}_fwd"
    assert attn.qk_dtype == qk_dtype
    assert all(got is given for got, given in zip(operands, (q, k, v), strict=True))
    assert written is out


@pytest.mark.cpu_only
@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
def test_plp_refuses_calls_no_backend_of_it_takes(launches: _Launches, qk_dtype: str) -> None:
    """A valid sequence length and a K/V cache plan raise: neither the PLP kernels nor a
    backend the layer delegates to takes them."""
    attn = _backend(qk_dtype)
    q, k, v = _random_qkv(6, 10)
    for name, value in dict(valid_seq_len=5, kv=object()).items():
        with pytest.raises(ValueError, match=f"takes no {name} \\(layer 3\\)"):
            attn.forward(q, k, v, **{name: value})
    assert not launches.calls


def _record_dense(monkeypatch: pytest.MonkeyPatch, attn: PlpAttention) -> list:
    """Replace the dense CUTEDSL backend of a PLP layer by a recorder of its calls."""
    calls: list = []

    def forward(q, k, v, **kwargs):
        calls.append((q, k, v, kwargs))
        return torch.empty_like(q)

    monkeypatch.setattr(attn._dense, "forward", forward)
    return calls


@pytest.mark.cpu_only
@pytest.mark.parametrize("head_dim", [HEAD_DIM, 64])
def test_plp_delegates_to_the_dense_kernels(
    launches: _Launches, monkeypatch: pytest.MonkeyPatch, head_dim: int
) -> None:
    """A call with a causal mask, and every call of a layer whose head dimension the kernels
    do not take, runs on the unquantized dense CUTEDSL backend of the layer with the tensors
    and the mask of the caller."""
    attn = PlpAttention(
        layer_idx=3, num_heads=4, head_dim=head_dim, quant_attention_config=_recipe("nvfp4")
    )
    assert type(attn._dense) is CuTeDSLAttention and attn._dense.quant_attention_config is None
    assert (attn._dense.num_heads, attn._dense.head_dim) == (4, head_dim)
    dense = _record_dense(monkeypatch, attn)
    q, k, v = (x[..., :head_dim].contiguous() for x in _random_qkv(6, 10))

    masks = [PredefinedAttentionMask.CAUSAL]
    if head_dim != HEAD_DIM:
        masks.append(PredefinedAttentionMask.FULL)
    for mask in masks:
        out = attn.forward(q, k, v, attention_mask=mask, timestep=None)
        got_q, got_k, got_v, kwargs = dense.pop()
        assert got_q is q and got_k is k and got_v is v
        assert kwargs == dict(attention_mask=mask, timestep=None)
        assert out.shape == q.shape
    assert not dense and not launches.calls


@pytest.mark.cpu_only
def test_plp_delegates_a_key_padding_mask_to_vanilla(
    launches: _Launches, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call with a key padding mask runs on VANILLA, which honours the mask, in the layout
    of VANILLA; the output comes back in the layout of the caller."""
    attn = _backend("nvfp4", num_kv_heads=2)
    dense = _record_dense(monkeypatch, attn)
    q, k, v = (x.float() for x in _random_qkv(6, 10, num_kv_heads=2, batch_size=2))
    mask = torch.ones(k.shape[:2], dtype=torch.bool)
    mask[0, 7:] = False
    out = attn.forward(q, k, v, key_padding_mask=mask, timestep=None)

    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask[:, None, None, :],
        enable_gqa=True,
    ).transpose(1, 2)
    assert out.shape == q.shape and torch.equal(out, expected)
    # The keys the mask excludes carry no weight.
    k[0, 7:] = 100.0
    assert torch.equal(attn.forward(q, k, v, key_padding_mask=mask)[0], expected[0])
    assert not dense and not launches.calls


@pytest.mark.cpu_only
def test_plp_layers_of_the_attention_module() -> None:
    """The Attention module builds self- and cross-attention layers on PlpAttention, and a
    layer the recipe excludes on the dense CUTEDSL backend."""
    config = _model_config(_recipe("nvfp4", ignore=["blocks.*.text_attn"]))
    layers = (
        Attention(HIDDEN_SIZE, NUM_HEADS, module_name="blocks.0.attn", config=config),
        Attention(
            HIDDEN_SIZE,
            NUM_HEADS,
            qkv_mode=QKVMode.SEPARATE_QKV,
            module_name="blocks.0.cross_attn",
            config=config,
        ),
        Attention(
            HIDDEN_SIZE,
            NUM_HEADS,
            qkv_mode=QKVMode.SEPARATE_QKV,
            separate_qkv_is_self_attention=True,
            module_name="blocks.1.attn",
            config=config,
        ),
    )
    assert all(type(layer.attn) is PlpAttention for layer in layers)
    excluded = Attention(HIDDEN_SIZE, NUM_HEADS, module_name="blocks.0.text_attn", config=config)
    assert type(excluded.attn) is CuTeDSLAttention
    assert excluded.attn.quant_attention_config is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
@pytest.mark.parametrize("flat", [False, True], ids=["4d", "3d"])
def test_plp_attention_module_passes_its_tensors_through(
    launches: _Launches, monkeypatch: pytest.MonkeyPatch, qk_dtype: str, flat: bool
) -> None:
    """Q, K and V of an Attention layer, [B, S, H, D] or [B, S, H * D], reach the launchers as
    views of the same memory, and the layer returns the output of the launcher flattened to
    [B, S, H * D] without a copy."""
    layer = Attention(HIDDEN_SIZE, NUM_HEADS, config=_model_config(_recipe(qk_dtype)))
    q, k, v = _random_qkv(6, 10)
    given = tuple(x.flatten(2) for x in (q, k, v)) if flat else (q, k, v)
    out = layer._attn_impl(*given, attention_mask=PredefinedAttentionMask.FULL, timestep=None)

    arguments = launches.calls[0][1]
    assert all(_same_memory(got, x) for got, x in zip(arguments[:3], (q, k, v), strict=True))
    written = launches.calls[-1][1][3]
    assert written.shape == q.shape and written.dtype == torch.bfloat16
    assert out.shape == (1, 6, HIDDEN_SIZE) and out.data_ptr() == written.data_ptr()

    # A causal call of the same layer reaches the dense backend and no PLP launcher.
    dense = _record_dense(monkeypatch, layer.attn)
    launched = len(launches.calls)
    layer._attn_impl(*given, attention_mask=PredefinedAttentionMask.CAUSAL, timestep=None)
    assert len(dense) == 1 and len(launches.calls) == launched
    assert all(_same_memory(got, x) for got, x in zip(dense[0][:3], (q, k, v), strict=True))


@pytest.mark.cpu_only
def test_plp_refuses_layers_it_does_not_serve() -> None:
    """A layer whose sequence is sharded across ranks and a model on a statically quantized
    FP8 checkpoint raise when the layer is built."""
    recipe = _recipe("nvfp4")
    sharded = SimpleNamespace(ulysses_size=2, cp_size=1)
    config = _model_config(recipe, visual_gen_mapping=sharded)
    with pytest.raises(ValueError, match="blocks.0.attn is sharded by sequence parallelism"):
        Attention(HIDDEN_SIZE, NUM_HEADS, module_name="blocks.0.attn", config=config)
    # A layer that keeps its whole sequence on every rank is served.
    whole = Attention(HIDDEN_SIZE, NUM_HEADS, config=config, enable_sequence_parallel=False)
    assert type(whole.attn) is PlpAttention

    static_fp8 = _model_config(recipe, quant_config=QuantConfig(quant_algo=QuantAlgo.FP8))
    with pytest.raises(ValueError, match="statically quantized FP8 checkpoint"):
        Attention(HIDDEN_SIZE, NUM_HEADS, module_name="blocks.0.attn", config=static_fp8)
    # FP8 projections quantized at load or per call carry no static scales.
    layer = Attention(HIDDEN_SIZE, NUM_HEADS, config=_model_config(recipe))
    layer.quant_config = static_fp8.quant_config
    for dynamic in (dict(dynamic_weight_quant=True), dict(force_dynamic_quantization=True)):
        dynamic_fp8 = static_fp8.model_copy(update=dynamic)
        layer.force_dynamic_quantization = dynamic_fp8.force_dynamic_quantization
        layer._check_plp_layer(dynamic_fp8, sequence_parallel=False)


@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
def test_plp_backend_runs_the_kernels_of_the_launchers(qk_dtype: str) -> None:
    """The output of the backend is, bit for bit, that of the launchers called directly on the
    same tensors."""
    device = _require_blackwell()
    q, k, v = _random_qkv(1100, 200, num_heads=64, num_kv_heads=8, device=device)
    out = _backend(qk_dtype, num_heads=64, num_kv_heads=8).forward(q, k, v)
    expected = torch.empty(q.shape, dtype=torch.bfloat16, device=device)
    if qk_dtype == "nvfp4":
        nvfp4.cute_dsl_fmha_plp_fwd(nvfp4.plp_prepare(q, k, v), expected)
    elif qk_dtype == "fp6":
        fp6_fp8.cute_dsl_fmha_plp_fp6_fwd(q, k, v, expected)
    else:
        fp6_fp8.cute_dsl_fmha_plp_fp8_fwd(q, k, v, expected)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    assert torch.equal(out, expected)


def test_plp_backend_delegates_causal_attention() -> None:
    """Causal attention on a PLP layer is, bit for bit, that of the dense CUTEDSL backend on the
    same tensors."""
    device = _require_blackwell()
    q, k, v = _random_qkv(96, 96, device=device)
    out = _backend("nvfp4").forward(q, k, v, attention_mask=PredefinedAttentionMask.CAUSAL)
    dense = CuTeDSLAttention(layer_idx=3, num_heads=NUM_HEADS, head_dim=HEAD_DIM)
    expected = dense.forward(q, k, v, attention_mask=PredefinedAttentionMask.CAUSAL)
    full = dense.forward(q, k, v)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    assert torch.equal(out, expected)
    assert not torch.equal(out, full)


@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
def test_plp_backend_refuses_operands_it_would_have_to_copy(qk_dtype: str) -> None:
    """Operands that are not contiguous BF16 raise: the backend neither casts nor copies."""
    device = _require_blackwell()
    attn = _backend(qk_dtype)
    q, k, v = _random_qkv(64, 64, device=device)
    with pytest.raises(ValueError, match="contiguous BF16"):
        attn.forward(q.float(), k, v)
    with pytest.raises(ValueError, match="contiguous BF16"):
        attn.forward(q, k[:, ::2], v[:, ::2])
