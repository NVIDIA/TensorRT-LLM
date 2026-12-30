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
"""CPU contract tests for MLA attention weight layouts and validation."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from tensorrt_llm._torch.attention.weights.mla import (
    MlaAttentionWeights,
    bind_mla_attention_weights,
    derive_mla_absorption_views,
    pack_mla_kv_b_proj,
    validate_mla_attention_packed_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.attention.mla import (
    assert_mla_attention_weights_match_layout,
    build_mla_attention_weight_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.attention.spec import MlaWeightLayout

pytestmark = pytest.mark.cpu_only


def _make_mla_tensors(
    *,
    hidden: int,
    heads: int,
    q_lora: int | None,
    kv_lora: int,
    nope: int,
    rope: int,
    v_dim: int,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor | None]:
    g = torch.Generator().manual_seed(23418)
    q_in = q_lora if q_lora is not None else hidden

    def rand(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)

    return {
        "q_a_proj": None if q_lora is None else rand((q_lora, hidden)),
        "q_a_layernorm": None if q_lora is None else rand((q_lora,)),
        "q_b_proj": rand((heads * (nope + rope), q_in)),
        "kv_a_proj_with_mqa": rand((kv_lora + rope, hidden)),
        "kv_a_layernorm": rand((kv_lora,)),
        "kv_b_raw": rand((heads * (nope + v_dim), kv_lora)),
        "o_proj": rand((hidden, heads * v_dim)),
    }


@pytest.mark.parametrize(
    ("hidden", "heads", "q_lora", "kv_lora", "nope", "rope", "v_dim"),
    [
        pytest.param(256, 8, 64, 64, 16, 8, 16, id="symmetric-q-lora"),
        pytest.param(256, 4, 64, 64, 16, 8, 32, id="asymmetric-v-head"),
        pytest.param(192, 4, None, 48, 16, 8, 16, id="no-q-lora"),
    ],
)
def test_mla_layout_pack_and_bind_match_reference(
    hidden: int,
    heads: int,
    q_lora: int | None,
    kv_lora: int,
    nope: int,
    rope: int,
    v_dim: int,
) -> None:
    tensors = _make_mla_tensors(
        hidden=hidden,
        heads=heads,
        q_lora=q_lora,
        kv_lora=kv_lora,
        nope=nope,
        rope=rope,
        v_dim=v_dim,
    )
    layout = build_mla_attention_weight_layout(
        num_heads=heads,
        qk_nope_head_dim=nope,
        v_head_dim=v_dim,
        has_q_lora=q_lora is not None,
    )
    kv_b_raw = tensors["kv_b_raw"]
    assert kv_b_raw is not None
    kv_b_regrouped = pack_mla_kv_b_proj(
        kv_b_raw,
        num_heads=heads,
        qk_nope_head_dim=nope,
        v_head_dim=v_dim,
        kv_lora_rank=kv_lora,
    )
    assert torch.equal(kv_b_regrouped, layout.kv_b_storage.apply(kv_b_raw))

    bundle = bind_mla_attention_weights(
        q_a_proj=tensors["q_a_proj"],
        q_a_layernorm=tensors["q_a_layernorm"],
        q_b_proj=tensors["q_b_proj"],
        kv_a_proj_with_mqa=tensors["kv_a_proj_with_mqa"],
        kv_a_layernorm=tensors["kv_a_layernorm"],
        kv_b_regrouped=kv_b_regrouped,
        o_proj=tensors["o_proj"],
        hidden_size=hidden,
        num_heads=heads,
        q_lora_rank=q_lora,
        kv_lora_rank=kv_lora,
        qk_nope_head_dim=nope,
        qk_rope_head_dim=rope,
        v_head_dim=v_dim,
        layout=layout,
    )
    assert_mla_attention_weights_match_layout(bundle, layout)

    if q_lora is None:
        assert bundle.q_a_proj is None and bundle.q_a_layernorm is None
    else:
        assert bundle.q_a_proj is not None and bundle.q_a_layernorm is not None
        assert tensors["q_a_proj"] is not None and tensors["q_a_layernorm"] is not None
        assert torch.equal(bundle.q_a_proj, tensors["q_a_proj"].t())
        assert torch.equal(bundle.q_a_layernorm, tensors["q_a_layernorm"])
    assert tensors["q_b_proj"] is not None
    assert tensors["kv_a_proj_with_mqa"] is not None
    assert tensors["kv_a_layernorm"] is not None
    assert tensors["o_proj"] is not None
    assert torch.equal(bundle.q_b_proj, tensors["q_b_proj"].t())
    assert torch.equal(bundle.kv_a_proj_with_mqa, tensors["kv_a_proj_with_mqa"].t())
    assert torch.equal(bundle.kv_a_layernorm, tensors["kv_a_layernorm"])
    assert torch.equal(bundle.o_proj, tensors["o_proj"].t())

    # Zero-copy absorption views agree with the two regrouped halves of kv_b_proj.
    raw3 = kv_b_raw.reshape(heads, nope + v_dim, kv_lora)
    assert torch.equal(bundle.k_b_proj_trans, raw3[:, :nope, :])
    assert torch.equal(bundle.v_b_proj_trans, raw3[:, nope:, :].transpose(1, 2))
    assert bundle.k_b_proj_trans.data_ptr() == kv_b_regrouped.data_ptr()
    assert bundle.kv_b_proj.data_ptr() == kv_b_regrouped.data_ptr()
    k_b, v_b_t = derive_mla_absorption_views(
        kv_b_regrouped,
        num_heads=heads,
        qk_nope_head_dim=nope,
        v_head_dim=v_dim,
        kv_lora_rank=kv_lora,
    )
    assert torch.equal(k_b, bundle.k_b_proj_trans)
    assert torch.equal(v_b_t, bundle.v_b_proj_trans)


def test_mla_validation_rejects_bad_bundles_strides_and_fingerprints() -> None:
    dims = dict(
        hidden_size=256,
        num_heads=8,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
    )
    tensors = _make_mla_tensors(
        hidden=256, heads=8, q_lora=64, kv_lora=64, nope=16, rope=8, v_dim=16
    )
    layout = build_mla_attention_weight_layout(
        num_heads=8,
        qk_nope_head_dim=16,
        v_head_dim=16,
        has_q_lora=True,
    )
    kv_b_regrouped = pack_mla_kv_b_proj(
        tensors["kv_b_raw"], num_heads=8, qk_nope_head_dim=16, v_head_dim=16, kv_lora_rank=64
    )
    bundle = bind_mla_attention_weights(
        q_a_proj=tensors["q_a_proj"],
        q_a_layernorm=tensors["q_a_layernorm"],
        q_b_proj=tensors["q_b_proj"],
        kv_a_proj_with_mqa=tensors["kv_a_proj_with_mqa"],
        kv_a_layernorm=tensors["kv_a_layernorm"],
        kv_b_regrouped=kv_b_regrouped,
        o_proj=tensors["o_proj"],
        **dims,
        layout=layout,
    )

    with pytest.raises(AssertionError, match="MlaAttentionWeights"):
        validate_mla_attention_packed_layout(cast(MlaAttentionWeights, SimpleNamespace()))

    # Row-major (contiguous instead of column-major weight.t()) fails stride validation.
    with pytest.raises(AssertionError, match="dense column-major"):
        assert_mla_attention_weights_match_layout(
            replace(bundle, q_b_proj=bundle.q_b_proj.contiguous()), layout
        )
    with pytest.raises(AssertionError, match="dense column-major"):
        assert_mla_attention_weights_match_layout(
            replace(bundle, o_proj=bundle.o_proj.contiguous()), layout
        )

    # Non-contiguous k_b or incorrectly materialized v_b_t fails.
    with pytest.raises(AssertionError, match="k_b_proj_trans must be contiguous"):
        assert_mla_attention_weights_match_layout(
            replace(
                bundle,
                k_b_proj_trans=bundle.k_b_proj_trans.transpose(0, 1).contiguous().transpose(0, 1),
            ),
            layout,
        )
    with pytest.raises(AssertionError, match="v_b_proj_trans must be a transposed contiguous"):
        assert_mla_attention_weights_match_layout(
            replace(bundle, v_b_proj_trans=bundle.v_b_proj_trans.contiguous()),
            layout,
        )
    # Equal K/V widths must still alias kv_b_proj at K=base and V=+kb.numel().
    with pytest.raises(AssertionError, match="k_b_proj_trans must alias the leading K block"):
        assert_mla_attention_weights_match_layout(
            replace(bundle, k_b_proj_trans=bundle.k_b_proj_trans.clone()),
            layout,
        )
    with pytest.raises(AssertionError, match="v_b_proj_trans must alias the trailing V block"):
        assert_mla_attention_weights_match_layout(
            replace(bundle, v_b_proj_trans=bundle.k_b_proj_trans.transpose(1, 2)),
            layout,
        )

    # Interleaved vs k_then_v kv_b_proj shares identical tensor shapes; only the attached
    # MlaWeightLayout fingerprint catches the regrouping mismatch, and untagged bundles
    # are rejected when validated against an expected interleaved layout.
    interleaved_layout = build_mla_attention_weight_layout(
        num_heads=8,
        qk_nope_head_dim=16,
        v_head_dim=16,
        has_q_lora=True,
        kv_b_group_order="interleaved",
    )
    assert isinstance(layout, MlaWeightLayout)
    assert layout.fingerprint() != interleaved_layout.fingerprint()
    assert "kv_b_group_order" in layout.diff_summary(interleaved_layout)
    with pytest.raises(AssertionError, match="MLA attention weight layout mismatch"):
        assert_mla_attention_weights_match_layout(
            replace(bundle, layout=interleaved_layout), layout
        )
    with pytest.raises(AssertionError, match="requires regrouped 'k_then_v'"):
        assert_mla_attention_weights_match_layout(replace(bundle, layout=None), interleaved_layout)
    with pytest.raises(AssertionError, match="weights.layout must be MlaWeightLayout"):
        assert_mla_attention_weights_match_layout(replace(bundle, layout=object()), layout)

    # MlaWeightLayout stays invariant across hidden_size, q_lora_rank, kv_lora_rank, and rope_dim.
    wider_tensors = _make_mla_tensors(
        hidden=512, heads=8, q_lora=128, kv_lora=96, nope=16, rope=12, v_dim=16
    )
    wider_kv_b = pack_mla_kv_b_proj(
        wider_tensors["kv_b_raw"], num_heads=8, qk_nope_head_dim=16, v_head_dim=16, kv_lora_rank=96
    )
    wider_bundle = bind_mla_attention_weights(
        q_a_proj=wider_tensors["q_a_proj"],
        q_a_layernorm=wider_tensors["q_a_layernorm"],
        q_b_proj=wider_tensors["q_b_proj"],
        kv_a_proj_with_mqa=wider_tensors["kv_a_proj_with_mqa"],
        kv_a_layernorm=wider_tensors["kv_a_layernorm"],
        kv_b_regrouped=wider_kv_b,
        o_proj=wider_tensors["o_proj"],
        hidden_size=512,
        num_heads=8,
        q_lora_rank=128,
        kv_lora_rank=96,
        qk_nope_head_dim=16,
        qk_rope_head_dim=12,
        v_head_dim=16,
        layout=layout,
    )
    assert_mla_attention_weights_match_layout(wider_bundle, layout)
