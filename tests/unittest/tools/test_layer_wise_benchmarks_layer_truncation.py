# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the layer-wise benchmark's first-N-layers truncation."""

import json
import types

import pytest

from tensorrt_llm.tools.layer_wise_benchmarks import layer_truncation as lt

pytestmark = pytest.mark.cpu_only


def _config(n, **extra):
    return types.SimpleNamespace(num_hidden_layers=n, architectures=["X"] * n, **extra)


def test_truncates_top_level_and_text_config():
    text = _config(10, layer_types=tuple(range(10)), full_attn_layers=[4, 8], sizes=[1, 2])
    cfg = _config(10, text_config=text, layer_types=list("abcdefghij"))
    assert lt.truncate_config(cfg, 4) == [
        "num_hidden_layers",
        "layer_types",
        "text_config.num_hidden_layers",
        "text_config.layer_types",
    ]
    assert cfg.num_hidden_layers == 4 and cfg.layer_types == list("abcd")
    assert text.num_hidden_layers == 4 and text.layer_types == (0, 1, 2, 3)
    # Index lists and lists of another length stay; models filter indices themselves.
    assert text.full_attn_layers == [4, 8] and text.sizes == [1, 2]
    assert cfg.architectures == ["X"] * 10


def test_text_config_only():
    text = _config(10)
    cfg = types.SimpleNamespace(text_config=text)
    assert lt.truncate_config(cfg, 3)
    assert text.num_hidden_layers == 3


def test_cuts_per_layer_lists_inside_dicts_and_restores():
    schedule = [0, 0, 1, 1, 0, 1]
    sparse = {"sparse_attention_freq": schedule, "block_size": 64, "heads": [8, 8]}
    cfg = _config(6, sparse_attention_config=sparse, layer_types=list("abcdef"))
    assert lt.truncate_config(cfg, 4, start=1)
    sliced = {
        "sparse_attention_freq": [0, 1, 1],
        "block_size": 64,
        "heads": [8, 8],
    }
    assert cfg.sparse_attention_config == sliced
    assert schedule == [0, 0, 1, 1, 0, 1]
    with lt.untruncated(cfg):
        assert cfg.num_hidden_layers == 6 and cfg.sparse_attention_config is sparse
        assert cfg.layer_types == list("abcdef")
        active = lt.build_config(cfg)
        assert active.num_hidden_layers == 3 and active.layer_types == list("bcd")
        assert cfg.num_hidden_layers == 6
    assert cfg.num_hidden_layers == 3 and cfg.layer_types == list("bcd")
    assert cfg.sparse_attention_config == sliced


@pytest.mark.parametrize("container", [list, tuple])
def test_middle_window_shifts_nested_attention_indices(container: type) -> None:
    attention = ["linear", "linear", "full", "linear", "full", "linear"]
    original = {"kda_layers": container([0, 1, 3, 5]), "full_attn_layers": container([2, 4])}
    cfg = _config(6, layer_types=attention, linear_attn_config=original)
    lt.truncate_config(cfg, 5, start=1)
    assert cfg.layer_types == attention[1:5]
    for key, kind in (("kda_layers", "linear"), ("full_attn_layers", "full")):
        expected = container(i for i, value in enumerate(cfg.layer_types) if value == kind)
        assert cfg.linear_attn_config[key] == expected
    with lt.untruncated(cfg):
        assert cfg.linear_attn_config is original
        assert cfg.layer_types is attention
    assert cfg.linear_attn_config["kda_layers"] == container([0, 2])
    assert original["kda_layers"] == container([0, 1, 3, 5])


def test_middle_window_treats_full_length_index_lists_as_indices() -> None:
    cfg = _config(4, linear_attn_config={"kda_layers": [0, 1, 2, 3], "full_attn_layers": []})
    lt.truncate_config(cfg, 3, start=1)
    assert cfg.linear_attn_config == {"kda_layers": [0, 1], "full_attn_layers": []}


def test_renumber_layer_patterns() -> None:
    patterns = [
        "lm_head",
        "model.layers.78*",
        "model.layers.2.mlp.gate",
        "*layers.79.eh_proj",
        "mtp.layers.0.mlp.experts",
        r"re:vision_tower\.encoder\.layers\.78\.mlp",
    ]
    assert lt.renumber_layer_patterns(patterns, 4, 78) == [
        "lm_head",
        "model.layers.4*",
        "model.layers.2.mlp.gate",
        "*layers.5.eh_proj",
        "mtp.layers.0.mlp.experts",
        r"re:vision_tower\.encoder\.layers\.78\.mlp",
    ]


def test_mtp_does_not_inherit_decoder_exclusions() -> None:
    patterns = [
        "model.layers.4.mlp.experts",
        "model.layers.4*",
        r"re:^model\.layers\.4\.mlp\.gate$",
        r"re:model\.layers\.78\.mlp\.experts",
    ]
    assert lt.renumber_layer_patterns(patterns, 4, 78) == [r"re:model\.layers\.4\.mlp\.experts"]
    # The same glob matches layer 7 and the original MTP layer 78.
    assert lt.renumber_layer_patterns(["model.layers.7*"], 7, 78) == ["model.layers.7*"]


def test_smaller_model_untouched():
    cfg = _config(5, layer_types=["a"] * 5)
    assert not lt.truncate_config(cfg, 8)
    assert cfg.num_hidden_layers == 5


def test_filter_keeps_moves_and_drops():
    entries = {
        "language_model.model.layers.0.w": 0,
        "language_model.model.layers.1.w": 1,
        "language_model.model.layers.3.w": 3,
        "model.language_model.layers.1.w": "glm1",  # GLM-5.3 spelling
        "model.language_model.layers.2.w": "glm2",
        "model.layers.4.mtp.w": 4,  # stored past the 4 layers: an MTP module
        "layers.1.experts": "q1",  # ModelOpt quantized_layers spelling
        "layers.2.experts": "q2",
        "language_model.model.embed_tokens.weight": "e",
        "vision_tower.encoder.layers.7.w": "v",
    }
    assert lt.filter_layer_keys(entries, 2, 4) == (3, 1)
    assert entries == {
        "language_model.model.layers.0.w": 0,
        "language_model.model.layers.1.w": 1,
        "model.language_model.layers.1.w": "glm1",
        "model.layers.2.mtp.w": 4,
        "layers.1.experts": "q1",
        "language_model.model.embed_tokens.weight": "e",
        "vision_tower.encoder.layers.7.w": "v",
    }


def test_filter_moves_onto_a_dropped_name_in_any_order():
    # The MTP layer comes first and takes the name of dropped layer 2.
    entries = {"model.layers.4.w": "mtp", "model.layers.2.w": "dropped", "model.layers.0.w": 0}
    assert lt.filter_layer_keys(entries, 2, 4) == (1, 1)
    assert entries == {"model.layers.2.w": "mtp", "model.layers.0.w": 0}


def test_filter_moves_onto_another_moved_name():
    # Two next-n layers past 4 layers, cut to 3: layer 5 lands on 4, the name layer 4 leaves.
    entries = {
        "model.layers.5.w": "mtp1",
        "model.layers.4.w": "mtp0",
        "model.layers.3.w": "dropped",
    }
    assert lt.filter_layer_keys(entries, 3, 4) == (1, 2)
    assert entries == {"model.layers.3.w": "mtp0", "model.layers.4.w": "mtp1"}


def test_filter_no_op_when_not_smaller():
    entries = {"model.layers.5.w": 5}
    assert lt.filter_layer_keys(entries, 8, 6) == (0, 0)
    assert entries == {"model.layers.5.w": 5}


def test_checkpoint_num_layers(tmp_path):
    assert lt.checkpoint_num_layers(str(tmp_path)) is None
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 93}}))
    assert lt.checkpoint_num_layers(str(tmp_path)) == 93


def test_middle_window_slices_config_dense_replace_and_restores():
    cfg = _config(
        10,
        layer_types=list("abcdefghij"),
        hybrid_override_pattern="MMMMM*****",
        first_k_dense_replace=3,
        full_attn_layers=[1, 4, 7, 9],
    )
    changed = lt.truncate_config(cfg, 8, start=4)
    assert set(changed) == {
        "num_hidden_layers",
        "layer_types",
        "hybrid_override_pattern",
        "first_k_dense_replace",
        "full_attn_layers",
    }
    assert cfg.num_hidden_layers == 4
    assert cfg.layer_types == list("efgh")
    assert cfg.hybrid_override_pattern == "M***"
    assert cfg.first_k_dense_replace == 0
    assert cfg.full_attn_layers == [0, 3]
    with lt.untruncated(cfg):
        assert cfg.num_hidden_layers == 10
        assert cfg.layer_types == list("abcdefghij")
        assert cfg.hybrid_override_pattern == "MMMMM*****"
        assert cfg.first_k_dense_replace == 3
        assert cfg.full_attn_layers == [1, 4, 7, 9]
    assert cfg.num_hidden_layers == 4
    assert cfg.hybrid_override_pattern == "M***"
    assert cfg.first_k_dense_replace == 0
    assert cfg.full_attn_layers == [0, 3]


def test_middle_window_partial_dense_overlap():
    cfg = _config(10, first_k_dense_replace=3)
    lt.truncate_config(cfg, 6, start=1)
    assert cfg.num_hidden_layers == 5
    assert cfg.first_k_dense_replace == 2


def test_filter_and_renumber_middle_window_with_mtp():
    entries = {
        "model.layers.0.w": 0,
        "model.layers.1.w": 1,
        "model.layers.2.w": 2,
        "model.layers.3.w": 3,
        "model.layers.4.w": 4,
        "model.layers.5.w": 5,
        "model.layers.6.mtp": "mtp0",
        "model.embed_tokens.weight": "emb",
    }
    dropped, moved = lt.filter_layer_keys(entries, 5, 6, start=2)
    assert (dropped, moved) == (3, 4)
    assert entries == {
        "model.layers.0.w": 2,
        "model.layers.1.w": 3,
        "model.layers.2.w": 4,
        "model.layers.3.mtp": "mtp0",
        "model.embed_tokens.weight": "emb",
    }
    patterns = [
        "lm_head",
        "model.layers.6*",
        "model.layers.3.mlp",
        "model.layers.0.mlp",
        "model.layers.5.mlp",
        "vision_tower.encoder.layers.0.mlp",
        "model.layers.*.attention",
    ]
    assert lt.renumber_layer_patterns(patterns, 5, 6, start=2) == [
        "lm_head",
        "model.layers.3*",
        "model.layers.1.mlp",
        "vision_tower.encoder.layers.0.mlp",
        "model.layers.*.attention",
    ]
    assert lt.renumber_layer_patterns(
        ["model.layers.1*.mlp.experts", "model.layers.0*.mlp", r"re:model[.]layers[.]13[.]q"],
        15,
        20,
        start=12,
    ) == [
        "model.layers.0.mlp.experts",
        "model.layers.1.mlp.experts",
        "model.layers.2.mlp.experts",
        r"re:model[.]layers[.]13[.]q",
    ]
