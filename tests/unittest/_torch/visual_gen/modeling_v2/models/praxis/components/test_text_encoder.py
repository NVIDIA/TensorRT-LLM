# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 text encoder: hidden layer, padding to 32, trimming, caching and weight loading."""

import copy
import json
from pathlib import Path

import pytest
import torch
import transformers

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.text_encoder import (
    PAD_TO_MULTIPLE_OF,
    PraxisTextEncoder,
    language_weights,
)

pytestmark = pytest.mark.cpu_only

PAD_ID = 0
# With CUDA present, transformers runs Qwen3.5's linear attention through the fla Triton kernels,
# which take CUDA tensors only; the pipeline runs the encoder on the GPU, so the tiny model does too.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBED = "model.language_model.embed_tokens.weight"
UP = "model.language_model.layers.0.mlp.up_proj.weight"
TEXT_NAMES = ["embed_tokens.weight", "layers.0.mlp.up_proj.weight"]
SHARD_1 = "model-00001-of-00002.safetensors"
SHARD_2 = "model-00002-of-00002.safetensors"


class _FakeTokenizer:
    """Word-level ids; pads on the right to the requested multiple, like the Qwen tokenizer call."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, *, text, pad_to_multiple_of, padding_side, **kwargs):
        assert padding_side == "right"
        self.calls.append(text[0])
        ids = [1 + (sum(map(ord, word)) % 100) for word in text[0].split(" ")]
        length = -(-len(ids) // pad_to_multiple_of) * pad_to_multiple_of
        mask = [1] * len(ids) + [0] * (length - len(ids))
        ids = ids + [PAD_ID] * (length - len(ids))
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([mask])}


def _tiny_config() -> transformers.Qwen3_5TextConfig:
    return transformers.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        # Qwen3.5 mixes gated-delta linear attention with full attention.
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
    )


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return transformers.Qwen3_5TextModel(_tiny_config()).float().to(DEVICE)


def _state_bytes(model: torch.nn.Module) -> int:
    """Bytes of the allocation behind the state of a prompt that pads to 32 tokens."""
    return PraxisTextEncoder(model, _FakeTokenizer()).encode("probe").untyped_storage().nbytes()


def test_encode_takes_layer_minus_three_and_trims_padding():
    model, tokenizer = _tiny_model(), _FakeTokenizer()
    encoder = PraxisTextEncoder(model, tokenizer)
    prompt = "pick up the red cube"
    states = encoder.encode(prompt)
    assert states.shape == (1, 5, 64)

    ids = tokenizer(text=[prompt], pad_to_multiple_of=PAD_TO_MULTIPLE_OF, padding_side="right")
    ids = {name: value.to(DEVICE) for name, value in ids.items()}
    out = model(
        ids["input_ids"],
        attention_mask=ids["attention_mask"],
        output_hidden_states=True,
        use_cache=False,
    )
    # hidden_states is [embeddings, layer 0, ..., layer N-2, norm(layer N-1)]: -3 is pre-norm.
    assert len(out.hidden_states) == model.config.num_hidden_layers + 1
    assert torch.equal(states, out.hidden_states[-3][:, :5])

    # Right padding leaves the kept tokens as they are without padding (the model is causal).
    unpadded = model(
        ids["input_ids"][:, :5], output_hidden_states=True, use_cache=False
    ).hidden_states[-3]
    torch.testing.assert_close(states, unpadded, rtol=1e-5, atol=1e-5)


def test_encode_caches_and_maps_blank_prompts_to_a_space():
    tokenizer = _FakeTokenizer()
    encoder = PraxisTextEncoder(_tiny_model(), tokenizer)
    first = encoder.encode("open the drawer")
    assert encoder.encode("open the drawer") is first
    # The blank prompts share the entry of one space.
    blank = encoder.encode("")
    assert encoder.encode("   ") is blank and encoder.encode(" ") is blank
    assert tokenizer.calls == ["open the drawer", " "]


def test_the_cache_keeps_recent_prompts_within_its_byte_budget():
    """A budget of two states keeps alternating prompts and drops the least recently used."""
    model, tokenizer = _tiny_model(), _FakeTokenizer()
    # Every prompt here pads to 32 tokens, so each state keeps an allocation of the same size.
    encoder = PraxisTextEncoder(model, tokenizer, cache_bytes=2 * _state_bytes(model))
    a, b = encoder.encode("pick a"), encoder.encode("place b")
    for _ in range(2):
        assert encoder.encode("pick a") is a and encoder.encode("place b") is b
    assert encoder.encode("pick a") is a  # now the most recent
    c = encoder.encode("push c")  # drops "place b", the least recently used
    assert encoder.encode("pick a") is a and encoder.encode("push c") is c
    assert tokenizer.calls == ["pick a", "place b", "push c"]
    again = encoder.encode("place b")
    assert tokenizer.calls[-1] == "place b" and again is not b
    assert torch.equal(again, b)


def test_the_cache_does_not_keep_a_state_larger_than_its_budget():
    """A trimmed state keeps its padded allocation, which is what the budget counts."""
    model, tokenizer = _tiny_model(), _FakeTokenizer()
    budget = _state_bytes(model) - 1
    encoder = PraxisTextEncoder(model, tokenizer, cache_bytes=budget)
    first = encoder.encode("pick a")
    assert first.numel() * first.element_size() < budget
    second = encoder.encode("pick a")
    assert tokenizer.calls == ["pick a", "pick a"] and second is not first
    assert torch.equal(second, first)


def test_states_that_share_an_allocation_count_it_once(monkeypatch):
    base = torch.zeros(1, 8, 4)
    encoder = PraxisTextEncoder(
        torch.nn.Identity(), _FakeTokenizer(), cache_bytes=base.untyped_storage().nbytes()
    )
    encoded: list[str] = []

    def encode(text: str) -> torch.Tensor:
        encoded.append(text)
        return base[:, : len(text)]

    monkeypatch.setattr(encoder, "_encode", encode)
    first, second = encoder.encode("ab"), encoder.encode("abc")
    assert encoder.encode("ab") is first and encoder.encode("abc") is second
    assert encoded == ["ab", "abc"]


def test_from_pretrained_keeps_the_rotary_frequencies_in_float32(tmp_path, monkeypatch):
    """The parameters take the requested dtype; the rotary frequencies stay float32."""
    from safetensors.torch import save_file

    config = _tiny_config()
    transformers.Qwen3_5Config(text_config=config).save_pretrained(tmp_path)
    reference = transformers.Qwen3_5TextModel(config)  # float32
    save_file(
        {f"model.language_model.{k}": v.contiguous() for k, v in reference.state_dict().items()},
        str(tmp_path / "model.safetensors"),
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: _FakeTokenizer()
    )
    encoder = PraxisTextEncoder.from_pretrained(
        tmp_path, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    model = encoder.model
    assert {param.dtype for param in model.parameters()} == {torch.bfloat16}
    for name in ("inv_freq", "original_inv_freq"):
        buffer, expected = getattr(model.rotary_emb, name), getattr(reference.rotary_emb, name)
        assert buffer.dtype == torch.float32 and torch.equal(buffer, expected), name
    positions = torch.arange(1, 4097)[None]
    x = torch.zeros(1, dtype=torch.bfloat16)
    cos, sin = model.rotary_emb(x, positions)
    expected_cos, expected_sin = reference.rotary_emb(x, positions)
    assert cos.dtype == torch.bfloat16
    assert torch.equal(cos, expected_cos) and torch.equal(sin, expected_sin)
    # Frequencies rounded to bf16, as a plain module cast leaves them, give other values.
    rounded = copy.deepcopy(reference.rotary_emb).to(torch.bfloat16)
    assert not torch.equal(rounded(x, positions)[1], expected_sin)


def test_real_qwen_text_tower_keys_match_the_model():
    """The text tower of the staged Qwen3.5-2B checkpoint loads into Qwen3_5TextModel by name."""
    from utils.llm_data import get_checkpoint

    path = Path(get_checkpoint("praxis-1/Qwen3.5-2B"))
    config = transformers.AutoConfig.from_pretrained(str(path), local_files_only=True)
    with torch.device("meta"):
        model = transformers.Qwen3_5TextModel(config.text_config)
    weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.language_model."
    checkpoint = {key[len(prefix) :] for key in weight_map if key.startswith(prefix)}
    assert set(model.state_dict()) == checkpoint
    assert config.text_config.hidden_size == 2048


def _save(path: Path, values: dict[str, float]) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({key: torch.full((2,), value) for key, value in values.items()}, str(path))


def _snapshot(tmp_path: Path, weight_map: dict[str, str]) -> Path:
    """A Hugging Face snapshot: an index, two shards linked to blobs, and an unlisted variant."""
    blobs, snapshot = tmp_path / "blobs", tmp_path / "snapshot"
    _save(blobs / "a", {EMBED: 1.0, "model.visual.patch.weight": 7.0})
    # The second shard also holds a copy of the embedding, which the index maps to the first.
    _save(blobs / "b", {UP: 3.0, EMBED: 5.0})
    snapshot.mkdir()
    (snapshot / SHARD_1).symlink_to(Path("..") / "blobs" / "a")
    (snapshot / SHARD_2).symlink_to(Path("..") / "blobs" / "b")
    _save(snapshot / "model.v2.safetensors", {EMBED: 2.0})
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return snapshot


def test_language_weights_prefer_the_single_file(tmp_path):
    snapshot = _snapshot(tmp_path, {EMBED: SHARD_1, UP: SHARD_2})
    _save(
        snapshot / "model.safetensors",
        {EMBED: 0.0, UP: 0.5, "model.visual.blocks.0.attn.qkv.weight": 1.0, "mtp.layers.0": 1.0},
    )
    weights = list(language_weights(snapshot))
    assert sorted(name for name, _ in weights) == TEXT_NAMES
    assert torch.equal(dict(weights)["embed_tokens.weight"], torch.zeros(2))


def test_language_weights_read_each_indexed_key_from_its_shard(tmp_path):
    """Neither the unlisted variant nor the copy in the other shard replaces the mapped weight."""
    weight_map = {EMBED: SHARD_1, UP: SHARD_2, "model.visual.patch.weight": SHARD_1}
    weights = list(language_weights(_snapshot(tmp_path, weight_map)))
    assert sorted(name for name, _ in weights) == TEXT_NAMES
    assert torch.equal(dict(weights)["embed_tokens.weight"], torch.full((2,), 1.0))
    assert torch.equal(dict(weights)["layers.0.mlp.up_proj.weight"], torch.full((2,), 3.0))


@pytest.mark.parametrize(
    "weight_map, error",
    [
        ({EMBED: f"/{SHARD_1}"}, "outside"),
        ({EMBED: f"../snapshot/{SHARD_1}"}, "outside"),
        ({EMBED: SHARD_1, "model.language_model.norm.weight": SHARD_2}, "lacks"),
    ],
    ids=["absolute_shard", "parent_shard", "missing_key"],
)
def test_language_weights_refuse_a_bad_index(tmp_path, weight_map, error):
    with pytest.raises(ValueError, match=error):
        list(language_weights(_snapshot(tmp_path, weight_map)))


def test_language_weights_take_the_only_file_without_an_index(tmp_path):
    _save(tmp_path / "text.safetensors", {EMBED: 4.0, "mtp.layers.0": 1.0})
    assert [name for name, _ in language_weights(tmp_path)] == ["embed_tokens.weight"]
    _save(tmp_path / "other.safetensors", {EMBED: 6.0})
    with pytest.raises(ValueError, match="instead of one"):
        list(language_weights(tmp_path))
