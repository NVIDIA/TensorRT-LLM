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
"""A tiny Lara Mini checkpoint and its Hugging Face reference outputs.

The checkpoint is rebuilt from a fixed seed in the published layout (fused GDN
``in_proj``, stacked experts, ``out_norm``), so only the reference outputs are
committed, in ``lara_mini_golden.json``: the fp32 prompt logprobs, how far the
reference's own bf16 run is from them, and a checksum of the weights they were
computed from. Regenerate them with a transformers release that ships ``lara_mini``
(5.24 or later)::

    python tests/unittest/_torch/modeling/_lara_mini_golden.py
"""

import hashlib
import json
import tempfile
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

GOLDEN_PATH = Path(__file__).with_name("lara_mini_golden.json")

TINY_CONFIG = {
    "architectures": ["LaraMiniForCausalLM"],
    "model_type": "lara_mini",
    "dtype": "bfloat16",
    "vocab_size": 512,
    "hidden_size": 256,
    "num_hidden_layers": 5,
    # Every mixer, with a window much shorter than the prompts.
    "layer_types": [
        "linear_attention",
        "sliding_attention",
        "linear_attention",
        "full_attention",
        "sliding_attention",
    ],
    "sliding_window": 16,
    # As in the released model, head_dim is not hidden_size / num_attention_heads.
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "attention_bias": False,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    # Two key heads, so the grouped Qwen3-Next layout differs from Lara Mini's.
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
    "norm_topk_prob": True,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "max_position_embeddings": 4096,
    "tie_word_embeddings": True,
    "bos_token_id": None,
    "eos_token_id": None,
    "pad_token_id": None,
}

PROMPTS = [list(range(3, 51)), [(7 * i) % 509 + 2 for i in range(64)]]
_SEED = 1234
# Larger than the 0.02 of a trained init, so that small implementation errors change the
# outputs; the router larger still, so that bf16 noise does not flip near-tied experts.
_WEIGHT_STD = 0.1
_ROUTER_STD = 1.0


def _attention_shapes(config: dict, prefix: str) -> dict[str, tuple[int, ...]]:
    hidden, head_dim = config["hidden_size"], config["head_dim"]
    q_size = config["num_attention_heads"] * head_dim
    kv_size = config["num_key_value_heads"] * head_dim
    return {
        f"{prefix}.self_attn.q_proj.weight": (q_size, hidden),
        f"{prefix}.self_attn.k_proj.weight": (kv_size, hidden),
        f"{prefix}.self_attn.v_proj.weight": (kv_size, hidden),
        f"{prefix}.self_attn.o_proj.weight": (hidden, q_size),
        f"{prefix}.self_attn.q_norm.weight": (head_dim,),
        f"{prefix}.self_attn.k_norm.weight": (head_dim,),
    }


def _gdn_shapes(config: dict, prefix: str) -> dict[str, tuple[int, ...]]:
    hidden, num_v_heads = config["hidden_size"], config["linear_num_value_heads"]
    key_dim = config["linear_key_head_dim"] * config["linear_num_key_heads"]
    value_dim = config["linear_value_head_dim"] * num_v_heads
    conv_dim = 2 * key_dim + value_dim
    return {
        # Rows [q | k | v | z | b | a].
        f"{prefix}.linear_attn.in_proj.weight": (conv_dim + value_dim + 2 * num_v_heads, hidden),
        f"{prefix}.linear_attn.conv1d.weight": (conv_dim, 1, config["linear_conv_kernel_dim"]),
        f"{prefix}.linear_attn.A_log": (num_v_heads,),
        f"{prefix}.linear_attn.dt_bias": (num_v_heads,),
        f"{prefix}.linear_attn.out_norm.weight": (config["linear_value_head_dim"],),
        f"{prefix}.linear_attn.out_proj.weight": (hidden, value_dim),
    }


def _moe_shapes(config: dict, prefix: str) -> dict[str, tuple[int, ...]]:
    hidden, num_experts = config["hidden_size"], config["num_experts"]
    moe_inter, shared_inter = (
        config["moe_intermediate_size"],
        config["shared_expert_intermediate_size"],
    )
    return {
        f"{prefix}.mlp.gate.weight": (num_experts, hidden),
        f"{prefix}.mlp.experts.gate_up_proj": (num_experts, 2 * moe_inter, hidden),
        f"{prefix}.mlp.experts.down_proj": (num_experts, hidden, moe_inter),
        f"{prefix}.mlp.shared_expert.gate_proj.weight": (shared_inter, hidden),
        f"{prefix}.mlp.shared_expert.up_proj.weight": (shared_inter, hidden),
        f"{prefix}.mlp.shared_expert.down_proj.weight": (hidden, shared_inter),
    }


def _checkpoint_shapes(config: dict) -> dict[str, tuple[int, ...]]:
    hidden = config["hidden_size"]
    shapes = {
        "model.embed_tokens.weight": (config["vocab_size"], hidden),
        "model.norm.weight": (hidden,),
    }
    for i, layer_type in enumerate(config["layer_types"]):
        prefix = f"model.layers.{i}"
        shapes[f"{prefix}.input_layernorm.weight"] = (hidden,)
        shapes[f"{prefix}.post_attention_layernorm.weight"] = (hidden,)
        mixer = _gdn_shapes if layer_type == "linear_attention" else _attention_shapes
        shapes.update(mixer(config, prefix))
        shapes.update(_moe_shapes(config, prefix))
    return shapes


def tiny_state_dict() -> dict[str, torch.Tensor]:
    """The tiny checkpoint's tensors, bf16, in the published names and layout."""
    generator = torch.Generator().manual_seed(_SEED)
    state_dict = {}
    for name, shape in sorted(_checkpoint_shapes(TINY_CONFIG).items()):
        if name.endswith(("norm.weight", "dt_bias")):
            tensor = 1 + 0.1 * torch.randn(shape, generator=generator)
        elif name.endswith("A_log"):
            tensor = torch.empty(shape).uniform_(1, 16, generator=generator).log()
        elif name.endswith("mlp.gate.weight"):
            tensor = _ROUTER_STD * torch.randn(shape, generator=generator)
        else:
            tensor = _WEIGHT_STD * torch.randn(shape, generator=generator)
        state_dict[name] = tensor.to(torch.bfloat16).contiguous()
    return state_dict


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        digest.update(name.encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def write_tiny_checkpoint(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(TINY_CONFIG, indent=2))
    save_file(tiny_state_dict(), str(directory / "model.safetensors"), metadata={"format": "pt"})
    return directory


@torch.no_grad()
def _prompt_logprobs(model: torch.nn.Module) -> list[list[float]]:
    """Per prompt, the logprob of each token after the first."""
    logprobs = []
    for prompt in PROMPTS:
        input_ids = torch.tensor([prompt])
        token_logprobs = torch.log_softmax(model(input_ids=input_ids).logits[0, :-1].float(), -1)
        logprobs.append(token_logprobs.gather(1, input_ids[0, 1:, None])[:, 0].tolist())
    return logprobs


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = write_tiny_checkpoint(Path(directory))
        logprobs = {
            dtype: _prompt_logprobs(
                AutoModelForCausalLM.from_pretrained(checkpoint, dtype=dtype).eval()
            )
            for dtype in (torch.float32, torch.bfloat16)
        }
    reference = torch.tensor(sum(logprobs[torch.float32], []))
    bf16 = torch.tensor(sum(logprobs[torch.bfloat16], []))
    golden = {
        "transformers": transformers.__version__,
        "weights_sha256": state_dict_sha256(tiny_state_dict()),
        "prompt_logprobs": logprobs[torch.float32],
        "bf16_mean_abs_diff": (bf16 - reference).abs().mean().item(),
    }
    GOLDEN_PATH.write_text(json.dumps(golden) + "\n")
    print(f"wrote {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
