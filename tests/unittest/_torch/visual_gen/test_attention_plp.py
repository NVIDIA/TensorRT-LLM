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

The tests that take ``launches`` replace the launchers by recorders and run no kernel; the
tests that run kernels need a Blackwell GPU. The kernels themselves are covered by
test_attention_cute_dsl_plp.py and test_attention_cute_dsl_plp_fp6_fp8.py.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.visual_gen.attention.attention import Attention, QKVMode
from tensorrt_llm._torch.visual_gen.attention.backends import (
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
    nvfp4,
    plp_attention_launcher,
    plp_fp6_fp8,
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

    for module, qk_dtype in ((nvfp4, "nvfp4"), (plp_fp6_fp8, "fp6"), (plp_fp6_fp8, "fp8")):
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


def test_plp_selection() -> None:
    """A PlpQuantAttentionConfig selects PlpAttention on CUTEDSL. The backend takes no padding
    of a sequence."""
    recipe = _recipe("nvfp4")
    assert get_quant_algorithm(recipe) == "plp_attention"
    assert get_visual_gen_attention_backend("CUTEDSL") is CuTeDSLAttention
    assert (
        get_visual_gen_attention_backend("cutedsl", quant_algorithm="plp_attention") is PlpAttention
    )

    config = AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe)
    assert get_padding_support(config) == (False, False, False)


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
    assert PlpAttention(**{**args, "num_kv_heads": 2}).num_kv_heads == 2

    for other in (None, QuantAttentionConfig(qk_dtype="nvfp4")):
        with pytest.raises(ValueError, match="needs a PlpQuantAttentionConfig"):
            PlpAttention(**{**args, "quant_attention_config": other})
    with pytest.raises(ValueError, match="multiple of the K/V heads, got 4 and 3 in layer 0"):
        PlpAttention(**{**args, "num_kv_heads": 3})
    with pytest.raises(ValueError, match="no sparse attention parameters"):
        PlpAttention(**args, sparse_params=object())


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


def test_plp_refuses_layers_it_does_not_serve() -> None:
    """A layer whose sequence is sharded across ranks raises when it is built; a layer of a
    model on a statically quantized FP8 checkpoint is served."""
    recipe = _recipe("nvfp4")
    sharded = SimpleNamespace(ulysses_size=2, cp_size=1)
    config = _model_config(recipe, visual_gen_mapping=sharded)
    with pytest.raises(ValueError, match="blocks.0.attn is sharded by sequence parallelism"):
        Attention(HIDDEN_SIZE, NUM_HEADS, module_name="blocks.0.attn", config=config)
    # A layer that keeps its whole sequence on every rank is served.
    whole = Attention(HIDDEN_SIZE, NUM_HEADS, config=config, enable_sequence_parallel=False)
    assert type(whole.attn) is PlpAttention

    static_fp8 = _model_config(recipe, quant_config=QuantConfig(quant_algo=QuantAlgo.FP8))
    layer = Attention(HIDDEN_SIZE, NUM_HEADS, module_name="blocks.0.attn", config=static_fp8)
    assert type(layer.attn) is PlpAttention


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
        plp_fp6_fp8.cute_dsl_fmha_plp_fp6_fwd(q, k, v, expected)
    else:
        plp_fp6_fp8.cute_dsl_fmha_plp_fp8_fwd(q, k, v, expected)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    assert torch.equal(out, expected)


def _fp32_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """FP32 attention of BF16 q [B, S_q, H, D] over k, v [B, S_k, H_kv, D], [B, S_q, H, D]."""
    torch.backends.cuda.matmul.allow_tf32 = False
    group = q.shape[2] // k.shape[2]
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for head in range(q.shape[2]):
        keys = k[:, :, head // group].float()
        scores = q[:, :, head].float() @ keys.transpose(1, 2) / math.sqrt(q.shape[-1])
        out[:, :, head] = scores.softmax(-1) @ v[:, :, head // group].float()
    return out


# Queries and keys of two video requests of Cosmos3-Super, which has 64 query heads on 8 K/V
# heads: the keys are the queries and 300 text tokens.
COSMOS3_SUPER_SIZES = [(2760, 3060), (11040, 11340)]
# Largest relative L2 error of the whole output against FP32 attention on normal operands.
FP32_ERROR_BOUND = 0.09


@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
@pytest.mark.parametrize("queries, keys", COSMOS3_SUPER_SIZES)
def test_plp_backend_matches_fp32_attention_at_cosmos3_sizes(
    queries: int, keys: int, qk_dtype: str
) -> None:
    device = _require_blackwell()
    q, k, v = _random_qkv(queries, keys, num_heads=64, num_kv_heads=8, device=device)
    out = _backend(qk_dtype, num_heads=64, num_kv_heads=8).forward(q, k, v).float()
    want = _fp32_attention(q, k, v)
    assert torch.isfinite(out).all()
    error = ((out - want).norm() / want.norm()).item()
    assert error <= FP32_ERROR_BOUND, error


@pytest.mark.parametrize(
    "qk_dtype, helpers",
    [("nvfp4", False), ("nvfp4", True), ("fp6", False), ("fp8", False), ("fp8", True)],
    ids=["nvfp4-slices", "nvfp4-helpers", "fp6-slices", "fp8-slices", "fp8-helpers"],
)
def test_plp_backend_matches_fp32_attention_with_a_split_last_wave(
    monkeypatch: pytest.MonkeyPatch, qk_dtype: str, helpers: bool
) -> None:
    """The output stays within the bound of FP32 attention when the kernel splits the last wave
    of its work tiles among the CTAs and merges their partial rows, in each way of splitting
    the kernel has. The number of queries follows the SMs of the GPU, so that the kernel splits
    on any of them."""
    device = _require_blackwell()
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp.kernels import (
        kernel_plp_fp6_fp8,
        kernel_plp_nvfp4,
    )
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp.kernels.tail_plan import (
        TailMode,
        tail_config,
    )

    heads, keys = 16, 2880
    fp6_kernel = kernel_plp_fp6_fp8.BlackwellRotatedFp6Attention
    fp8_kernel = kernel_plp_fp6_fp8.BlackwellRotatedFp8Attention
    limits, key_tile, launcher = {
        "nvfp4": (kernel_plp_nvfp4.TAIL_LIMITS, kernel_plp_nvfp4.TILE, nvfp4),
        "fp6": (fp6_kernel.tail_limits, fp6_kernel.key_tile, plp_fp6_fp8),
        "fp8": (fp8_kernel.tail_limits, fp8_kernel.key_tile, plp_fp6_fp8),
    }[qk_dtype]
    mode = TailMode.HELPERS if helpers else TailMode.SLICES
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    key_tiles = -(-keys // key_tile)
    query_tiles = next(
        tiles
        for tiles in range(1, 257)
        if (plan := tail_config(limits, sms, 1, tiles, heads, heads, key_tiles, False)) is not None
        and plan.mode is mode
    )
    plans = []

    def recording(*args):
        plans.append(tail_config(*args))
        return plans[-1]

    monkeypatch.setattr(launcher, "tail_config", recording)
    q, k, v = _random_qkv(
        256 * query_tiles, keys, num_heads=heads, num_kv_heads=heads, device=device
    )
    out = _backend(qk_dtype, num_heads=heads, num_kv_heads=heads).forward(q, k, v).float()
    want = _fp32_attention(q, k, v)
    assert [plan.mode for plan in plans] == [mode]
    assert torch.isfinite(out).all()
    error = ((out - want).norm() / want.norm()).item()
    assert error <= FP32_ERROR_BOUND, error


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


def test_plp_backend_delegates_another_head_dimension() -> None:
    """Full attention on a PLP layer whose head dimension the kernels do not take is, bit for
    bit, that of the dense CUTEDSL backend on the same tensors."""
    device = _require_blackwell()
    head_dim = 64
    q, k, v = (x[..., :head_dim].contiguous() for x in _random_qkv(96, 96, device=device))
    attn = PlpAttention(
        layer_idx=3, num_heads=NUM_HEADS, head_dim=head_dim, quant_attention_config=_recipe("nvfp4")
    )
    out = attn.forward(q, k, v)
    dense = CuTeDSLAttention(layer_idx=3, num_heads=NUM_HEADS, head_dim=head_dim)
    expected = dense.forward(q, k, v)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    assert torch.equal(out, expected)


@pytest.mark.parametrize("qk_dtype", QK_DTYPES)
@pytest.mark.parametrize(
    "capability", [(9, 0), (10, 7), (12, 0)], ids=["sm_90", "sm_107", "sm_120"]
)
def test_plp_launchers_refuse_another_gpu(
    monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int], qk_dtype: str
) -> None:
    """On a GPU the kernels do not run on, the first launch raises and names the GPU."""
    device = _require_blackwell()
    q, k, v = _random_qkv(64, 64, device=device)
    out = torch.empty_like(q)
    arch = f"sm_{capability[0]}{capability[1]}a"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    # The launchers of the FP6 and FP8 kernels look at the GPU in their first launch on a device.
    monkeypatch.setattr(plp_fp6_fp8, "_SIDE_STREAMS", {})
    with pytest.raises(ValueError, match=f"Unsupported GPU architecture {arch}. Supported"):
        plp_attention_launcher(qk_dtype)(q, k, v, out)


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
