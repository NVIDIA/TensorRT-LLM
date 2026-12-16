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
"""Tests for the PLPA attention backend of VisualGen: its selection from the config, the layers
and calls it refuses, and the tensors it hands to the kernel launchers.

The tests marked ``cpu_only`` replace the launchers by recorders (``launches``) and run no
kernel; the others need a Blackwell GPU. The kernels themselves are covered by
test_attention_cute_dsl_plpa.py and test_attention_cute_dsl_plpa_fp8.py.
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
from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import PlpaAttention
from tensorrt_llm._torch.visual_gen.attention.backends.utils import (
    get_padding_support,
    get_quant_algorithm,
)
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plpa import fp8, nvfp4
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    PlpQuantAttentionConfig,
    QuantAttentionConfig,
)

HEAD_DIM = 128
QK_DTYPES = ("nvfp4", "fp8")
NUM_HEADS = 4
HIDDEN_SIZE = NUM_HEADS * HEAD_DIM


class _Launches:
    """The calls of the kernel launchers during a test, in order, as (name, arguments)."""

    def __init__(self) -> None:
        self.calls: list = []
        # What the recorder of ``plpa_prepare`` returns in place of the operands of the kernel.
        self.prepared = object()


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch) -> _Launches:
    """Replace the kernel launchers by recorders that run no kernel."""
    recorded = _Launches()

    def prepare(q, k, v):
        recorded.calls.append(("plpa_prepare", (q, k, v)))
        return recorded.prepared

    def attend(inputs, out):
        recorded.calls.append(("cute_dsl_fmha_plpa_fwd", (inputs, out)))

    def attend_fp8(q, k, v, out, long=None):
        recorded.calls.append(("cute_dsl_fmha_plpa_fp8_fwd", (q, k, v, out, long)))

    monkeypatch.setattr(nvfp4, "plpa_prepare", prepare)
    monkeypatch.setattr(nvfp4, "cute_dsl_fmha_plpa_fwd", attend)
    monkeypatch.setattr(fp8, "cute_dsl_fmha_plpa_fp8_fwd", attend_fp8)
    return recorded


def _require_blackwell() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for CuTe DSL kernels.")
    major, minor = torch.cuda.get_device_capability()
    if f"sm_{major}{minor}a" not in ("sm_100a", "sm_103a"):
        pytest.skip("The PLPA attention kernels require a Blackwell GPU.")
    return torch.device("cuda:0")


def _recipe(qk_dtype: str, **fields) -> PlpQuantAttentionConfig:
    return PlpQuantAttentionConfig(qk_dtype=qk_dtype, **fields)


def _backend(qk_dtype: str, num_heads: int = NUM_HEADS, num_kv_heads: int | None = None):
    """A PLPA layer from the factory."""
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
    assert type(attn) is PlpaAttention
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
def test_plpa_selection() -> None:
    """A PlpQuantAttentionConfig selects PlpaAttention on CUTEDSL. No other backend and no
    sparse algorithm serves the recipe, so the selection raises for them instead of returning
    their class. The backend takes no padding of a sequence."""
    recipe = _recipe("nvfp4")
    assert get_quant_algorithm(recipe) == "plpa_attention"
    assert get_visual_gen_attention_backend("CUTEDSL") is CuTeDSLAttention
    assert (
        get_visual_gen_attention_backend("cutedsl", quant_algorithm="plpa_attention")
        is PlpaAttention
    )
    for backend in ("VANILLA", "TRTLLM", "CUDNN", "FLASHINFER", "FA4"):
        with pytest.raises(ValueError, match=f"got backend '{backend}'"):
            get_visual_gen_attention_backend(backend, quant_algorithm="plpa_attention")
    for sparse_algorithm in ("vsa", "sol_attn", "skip_softmax"):
        with pytest.raises(ValueError, match=f"sparse algorithm '{sparse_algorithm}'"):
            get_visual_gen_attention_backend("CUTEDSL", sparse_algorithm, "plpa_attention")

    assert not PlpaAttention.support_key_padding_mask()
    assert not PlpaAttention.support_valid_seq_len()
    assert not PlpaAttention.support_lse()
    config = AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe)
    assert get_padding_support(config) == (False, False, False)


@pytest.mark.cpu_only
@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
def test_plpa_layer_construction(qk_dtype: str) -> None:
    """A layer needs a PLPA config, the head dimension of the kernels and a number of query
    heads that is a multiple of the K/V heads; any other layer raises."""
    args = dict(
        layer_idx=0, num_heads=4, head_dim=HEAD_DIM, quant_attention_config=_recipe(qk_dtype)
    )
    attn = PlpaAttention(**args)
    assert (attn.num_heads, attn.num_kv_heads, attn.head_dim) == (4, 4, HEAD_DIM)
    assert attn.preferred_layout is AttentionTensorLayout.NHD
    assert not attn.support_kv_cache()
    assert PlpaAttention(**{**args, "num_kv_heads": 2}).num_kv_heads == 2

    for other in (None, QuantAttentionConfig(qk_dtype="nvfp4")):
        with pytest.raises(ValueError, match="needs a PlpQuantAttentionConfig"):
            PlpaAttention(**{**args, "quant_attention_config": other})
    with pytest.raises(ValueError, match="head dimension 128, got 64 in layer 0"):
        PlpaAttention(**{**args, "head_dim": 64})
    with pytest.raises(ValueError, match="multiple of the K/V heads, got 4 and 3 in layer 0"):
        PlpaAttention(**{**args, "num_kv_heads": 3})
    with pytest.raises(ValueError, match="no sparse attention parameters"):
        PlpaAttention(**args, sparse_params=object())


@pytest.mark.cpu_only
@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
def test_plpa_hands_the_call_to_the_launchers(launches: _Launches, qk_dtype: str) -> None:
    """A call reaches the launchers of its Q/K format with the tensors of the caller, not
    copies, and a BF16 output of the shape of Q that the backend returns. The FP8 launcher
    gets no kernel name, so it picks the short or the long kernel itself."""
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
    if qk_dtype == "nvfp4":
        (prepare, operands), (attend, (inputs, written)) = launches.calls
        assert (prepare, attend) == ("plpa_prepare", "cute_dsl_fmha_plpa_fwd")
        assert inputs is launches.prepared
    else:
        ((attend, (*operands, written, long)),) = launches.calls
        assert attend == "cute_dsl_fmha_plpa_fp8_fwd"
        assert long is None
    assert all(got is given for got, given in zip(operands, (q, k, v), strict=True))
    assert written is out


@pytest.mark.cpu_only
@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
def test_plpa_refuses_calls_the_kernels_do_not_take(launches: _Launches, qk_dtype: str) -> None:
    """A causal mask, a key padding mask, a valid sequence length and a K/V cache plan raise:
    the kernels attend every key of a call, and no other backend runs the call."""
    attn = _backend(qk_dtype)
    q, k, v = _random_qkv(6, 10)
    with pytest.raises(ValueError, match="full attention only.* in layer 3"):
        attn.forward(q, k, v, attention_mask=PredefinedAttentionMask.CAUSAL)
    refused = dict(
        key_padding_mask=torch.ones(k.shape[:2], dtype=torch.bool),
        valid_seq_len=5,
        kv=object(),
    )
    for name, value in refused.items():
        with pytest.raises(ValueError, match=f"takes no {name}"):
            attn.forward(q, k, v, **{name: value})
    assert not launches.calls


@pytest.mark.cpu_only
def test_plpa_layers_of_the_attention_module() -> None:
    """The Attention module builds self- and cross-attention layers on PlpaAttention, and a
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
    assert all(type(layer.attn) is PlpaAttention for layer in layers)
    excluded = Attention(HIDDEN_SIZE, NUM_HEADS, module_name="blocks.0.text_attn", config=config)
    assert type(excluded.attn) is CuTeDSLAttention
    assert excluded.attn.quant_attention_config is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
@pytest.mark.parametrize("flat", [False, True], ids=["4d", "3d"])
def test_plpa_attention_module_passes_its_tensors_through(
    launches: _Launches, qk_dtype: str, flat: bool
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
    written = launches.calls[-1][1][1 if qk_dtype == "nvfp4" else 3]
    assert written.shape == q.shape and written.dtype == torch.bfloat16
    assert out.shape == (1, 6, HIDDEN_SIZE) and out.data_ptr() == written.data_ptr()

    with pytest.raises(ValueError, match="full attention only"):
        layer._attn_impl(*given, attention_mask=PredefinedAttentionMask.CAUSAL)


@pytest.mark.cpu_only
def test_plpa_refuses_layers_it_does_not_serve() -> None:
    """A layer whose sequence is sharded across ranks and a model on a statically quantized
    FP8 checkpoint raise when the layer is built."""
    recipe = _recipe("nvfp4")
    sharded = SimpleNamespace(ulysses_size=2, cp_size=1)
    config = _model_config(recipe, visual_gen_mapping=sharded)
    with pytest.raises(ValueError, match="blocks.0.attn is sharded by sequence parallelism"):
        Attention(HIDDEN_SIZE, NUM_HEADS, module_name="blocks.0.attn", config=config)
    # A layer that keeps its whole sequence on every rank is served.
    whole = Attention(HIDDEN_SIZE, NUM_HEADS, config=config, enable_sequence_parallel=False)
    assert type(whole.attn) is PlpaAttention

    static_fp8 = _model_config(recipe, quant_config=QuantConfig(quant_algo=QuantAlgo.FP8))
    with pytest.raises(ValueError, match="statically quantized FP8 checkpoint"):
        Attention(HIDDEN_SIZE, NUM_HEADS, module_name="blocks.0.attn", config=static_fp8)
    # FP8 projections quantized at load or per call carry no static scales.
    layer = Attention(HIDDEN_SIZE, NUM_HEADS, config=_model_config(recipe))
    layer.quant_config = static_fp8.quant_config
    for dynamic in (dict(dynamic_weight_quant=True), dict(force_dynamic_quantization=True)):
        dynamic_fp8 = static_fp8.model_copy(update=dynamic)
        layer.force_dynamic_quantization = dynamic_fp8.force_dynamic_quantization
        layer._check_plpa_layer(dynamic_fp8, sequence_parallel=False)


@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
def test_plpa_backend_runs_the_kernels_of_the_launchers(qk_dtype: str) -> None:
    """The output of the backend is, bit for bit, that of the launchers called directly on the
    same tensors."""
    device = _require_blackwell()
    q, k, v = _random_qkv(1100, 200, num_heads=64, num_kv_heads=8, device=device)
    out = _backend(qk_dtype, num_heads=64, num_kv_heads=8).forward(q, k, v)
    expected = torch.empty(q.shape, dtype=torch.bfloat16, device=device)
    if qk_dtype == "nvfp4":
        nvfp4.cute_dsl_fmha_plpa_fwd(nvfp4.plpa_prepare(q, k, v), expected)
    else:
        fp8.cute_dsl_fmha_plpa_fp8_fwd(q, k, v, expected)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    assert torch.equal(out, expected)


@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
def test_plpa_backend_refuses_operands_it_would_have_to_copy(qk_dtype: str) -> None:
    """Operands that are not contiguous BF16 raise: the backend neither casts nor copies."""
    device = _require_blackwell()
    attn = _backend(qk_dtype)
    q, k, v = _random_qkv(64, 64, device=device)
    with pytest.raises(ValueError, match="contiguous BF16"):
        attn.forward(q.float(), k, v)
    with pytest.raises(ValueError, match="contiguous BF16"):
        attn.forward(q, k[:, ::2], v[:, ::2])
