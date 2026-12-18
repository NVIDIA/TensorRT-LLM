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
"""Whole-model gate for the inkling2 modeling_v2 target inkling_2_small_nvfp4__sm_103__tep4.

The test passes `modeling_v2="require"`: there is no built-in implementation of this
architecture, so `auto` would resolve to the same target, but `require` states that this is the
target under test.
"""

from typing import Any, Callable, Optional

import pytest
from PIL import Image, ImageDraw, ImageFont

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig
from tensorrt_llm.llmapi.llm_args import MambaStateConfig

from .....conftest import llm_models_root
from ....accuracy_core import GSM8KInferenceX, LlmapiAccuracyTestHarness
from ..._env import scoped_env_overrides

skip_not_sm103 = pytest.mark.skipif(
    get_sm_version() != 103, reason="the target is certified on sm_103 (GB300) only"
)


class TestModelingV2Inkling2SmallNvfp4Sm103Tep4(LlmapiAccuracyTestHarness):
    """Inkling-2-Small as released, on one GB300 tray with attention TP4 and MoE EP4.

    The checkpoint stores NVFP4 experts in layers 0-39 and MXFP8 in 40-47; the KV cache is BF16.
    The protocol is GSM8K under InferenceX (`GSM8KInferenceX`): the chat template with the
    template's default reasoning effort, strict-match scoring. The reference is the model's
    SGLang implementation measured under the same protocol on the same tray.
    """

    MODEL_NAME = "thinkingmachines/Inkling-2-Small"
    MODEL_PATH = f"{llm_models_root()}/Inkling-2-Small"
    IMAGE_ID = 200054
    #: Tokens between the periodic snapshots of `test_gsm8k_block_reuse`.
    SNAPSHOT_INTERVAL = 256

    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    def test_gsm8k(self) -> None:
        """The eager baseline."""
        self._gsm8k(
            max_num_tokens=16384,
            cuda_graph_config=None,
            disable_overlap_scheduler=True,
            enable_chunked_prefill=False,
        )

    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    def test_gsm8k_cuda_graphs_overlap(self) -> None:
        """Decode CUDA graphs, the overlap scheduler and chunked prefill (`_fast`)."""
        self._gsm8k(**self._fast())

    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    def test_gsm8k_block_reuse(self) -> None:
        """`_fast` with KV cache block reuse, then prompts that restore a saved prefix.

        The KV cache saves each request's convolution windows at the end of its prompt and every
        256 tokens of it. GSM8K draws the examples of each question anew, so its prompts share few
        snapshot points, if any: the run saves snapshots and restores almost none. The restore
        probes (`_restore_probes`) then run on the same engine.
        """
        snapshots = MambaStateConfig(
            additional_snapshot_offsets_from_end=[0],
            periodic_snapshot_interval=self.SNAPSHOT_INTERVAL,
        )
        self._gsm8k(
            kv_cache_config=KvCacheConfig(
                free_gpu_memory_fraction=0.6, enable_block_reuse=True, mamba_state_config=snapshots
            ),
            after=self._restore_probes,
            **self._fast(),
        )

    def _restore_probes(self, llm: LLM) -> None:
        """Questions about one list of facts; each prompt after the first restores a snapshot.

        The prompts share the chat header and the list, about 1,700 tokens, and end in their own
        question. The first prompt finds nothing to restore and saves its snapshots. The other
        prompts run together. Each restores the last snapshot in the shared tokens, computes the
        rest of its prompt, and answers right.
        """
        facts, probes = _locker_probes()
        prompts = [
            llm.tokenizer.apply_chat_template(
                [{"role": "user", "content": facts + question}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="none",
            )
            for question, _ in probes
        ]
        params = SamplingParams(max_tokens=32, temperature=0.0)
        outputs = [*llm.generate(prompts[:1], params), *llm.generate(prompts[1:], params)]
        ids = [output.prompt_token_ids for output in outputs]
        shared = next(
            (i for i, column in enumerate(zip(*ids)) if len(set(column)) > 1), min(map(len, ids))
        )
        restorable = shared // self.SNAPSHOT_INTERVAL * self.SNAPSHOT_INTERVAL
        assert restorable >= 4 * self.SNAPSHOT_INTERVAL, f"the prompts share {shared} tokens"
        failures = []
        if outputs[0].cached_tokens:
            failures.append(f"the first prompt restored {outputs[0].cached_tokens} tokens")
        for (question, words), output in zip(probes, outputs):
            answer = output.outputs[0].text.lower()
            if any(word not in answer for word in words):
                failures.append(f"{question!r}: {answer!r} lacks {words}")
        for (question, _), output in zip(probes[1:], outputs[1:]):
            if not restorable <= output.cached_tokens < len(output.prompt_token_ids):
                failures.append(
                    f"{question!r}: restored {output.cached_tokens} tokens, not the {restorable} "
                    "up to the last snapshot the prompts share"
                )
        assert not failures, failures

    @staticmethod
    def _fast() -> dict:
        """Decode CUDA graphs, the overlap scheduler and chunked prefill, as the guide sets them.

        A decode batch is padded up to the next captured size. The step budget is 512 tokens
        instead of the guide's 8192, so that chunked prefill splits the 5-shot prompts of about
        1000 tokens across steps.
        """
        return dict(
            max_num_tokens=512,
            cuda_graph_config=CudaGraphConfig(
                batch_sizes=[1, 2, 4, 8, 16, 32, 64], enable_padding=True
            ),
            disable_overlap_scheduler=False,
            enable_chunked_prefill=True,
        )

    def _gsm8k(
        self,
        kv_cache_config: Optional[KvCacheConfig] = None,
        after: Optional[Callable[[LLM], None]] = None,
        **deployment: Any,
    ) -> None:
        """Score GSM8K on an engine of this deployment; `after` then runs on the same engine."""
        # Every Modeling V2 accuracy engine is built in an environment scope
        # (test_modeling_v2_env_scope.py); this one overrides nothing.
        with (
            scoped_env_overrides({}) as rank_env,
            LLM(
                self.MODEL_PATH,
                tensor_parallel_size=4,
                moe_expert_parallel_size=4,
                modeling_v2="require",
                max_seq_len=32768,
                max_batch_size=64,
                # Unless the test turns it on, block reuse stays off: the target's model defaults
                # turn it off.
                kv_cache_config=kv_cache_config or KvCacheConfig(free_gpu_memory_fraction=0.6),
                env_overrides=rank_env,
                **deployment,
            ) as llm,
        ):
            task = GSM8KInferenceX(self.MODEL_NAME)
            task.evaluate(llm)
            if after is not None:
                after(llm)

    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    def test_image_probes(self) -> None:
        """Images whose answers leave no doubt, all answered right.

        Colors, counts, words, shapes, two images in order and one image of 875 tiles, each
        through the chat template with one placeholder token per 40x40-pixel tile, under decode
        CUDA graphs, the overlap scheduler and chunked prefill (`_fast`). A step takes 512 tokens,
        so the prefill splits the 875-tile image across steps. No engine serves this model's
        images as a reference, so the probes are the gate.
        """
        deployment = self._fast()
        with (
            scoped_env_overrides({}) as rank_env,
            LLM(
                self.MODEL_PATH,
                tensor_parallel_size=4,
                moe_expert_parallel_size=4,
                modeling_v2="require",
                max_seq_len=32768,
                max_batch_size=64,
                kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.6),
                env_overrides=rank_env,
                **deployment,
            ) as llm,
        ):
            probes = _image_probes()
            requests = []
            for images, question, _ in probes:
                content = [{"type": "image"} for _ in images] + [{"type": "text", "text": question}]
                prompt = llm.tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort="none",
                )
                requests.append({"prompt": prompt, "multi_modal_data": {"image": images}})
            outputs = llm.generate(requests, SamplingParams(max_tokens=128, temperature=0.0))
        failures = []
        for (images, question, words), output in zip(probes, outputs):
            answer = output.outputs[0].text.lower()
            positions = [_first(answer, spellings) for spellings in words]
            if -1 in positions or positions != sorted(positions):
                failures.append(f"{question!r}: {answer!r} lacks {words}")
            tiles = sum(-(-img.height // 40) * -(-img.width // 40) for img in images)
            if output.prompt_token_ids.count(self.IMAGE_ID) != tiles:
                failures.append(f"{question!r}: not one placeholder per tile ({tiles})")
        assert not failures, failures
        longest = max(len(output.prompt_token_ids) for output in outputs)
        assert longest > deployment["max_num_tokens"], "no probe is longer than a step"


def _locker_probes():
    """160 lockers and what each holds, with questions about six of them.

    Returns the list and (question, the words of its answer). The prompt of the first question is
    the one that saves the list.
    """
    colors = ("red", "green", "blue", "yellow", "white", "black", "orange", "purple")
    objects = (
        "kettle", "ladder", "violin", "helmet", "lantern", "compass", "blanket", "hammer",
        "teapot", "camera", "umbrella", "basket", "guitar", "candle", "bicycle", "mirror",
        "bucket", "pillow", "wrench", "trumpet", "kite", "anchor", "saddle", "telescope",
        "typewriter",
    )  # fmt: skip
    holds = {i: (colors[i % 8], objects[i * 7 % 25]) for i in range(1, 161)}
    facts = "A warehouse has numbered lockers.\n"
    facts += "".join(
        f"Locker {i} holds a {color} {thing}.\n" for i, (color, thing) in holds.items()
    )
    ask = "\nWhat does locker {} hold? Answer with the color and the object."
    return facts, [(ask.format(i), holds[i]) for i in (5, 48, 77, 102, 139, 160)]


_COLORS = {"red": (220, 20, 20), "green": (20, 170, 40), "blue": (20, 40, 220)}


def _circles(count, size=None):
    """`count` blue circles 60 pixels wide, spread evenly along a row.

    They stand 60 pixels apart unless `size` is given, since crowded circles leave the count in
    doubt.
    """
    width, height = size or (120 * count, 240)
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for i in range(count):
        x = (2 * i + 1) * width // (2 * count) - 30
        draw.ellipse([x, height // 2 - 30, x + 60, height // 2 + 30], fill=_COLORS["blue"])
    return image


def _word(word):
    image = Image.new("RGB", (360, 160), (255, 255, 255))
    ImageDraw.Draw(image).text((30, 40), word, fill=(0, 0, 0), font=ImageFont.load_default(size=72))
    return image


def _first(text, spellings):
    """Where the earliest of `spellings` starts in `text`, or -1."""
    return min((i for i in (text.find(s) for s in spellings) if i >= 0), default=-1)


def _image_probes():
    """(images, question, the words the answer holds in order, each as its accepted spellings)."""
    one_word = " Answer with one word."
    count = "How many circles are in this image? Answer with a number."
    probes = [
        ([Image.new("RGB", (160, 120), rgb)], "What color is this image?" + one_word, [(name,)])
        for name, rgb in _COLORS.items()
    ]
    probes += [([_circles(n)], count, [(str(n), name)])
               for n, name in ((2, "two"), (3, "three"), (5, "five"))]  # fmt: skip
    probes += [([_word(w)], "What word is written in this image?" + one_word, [(w.lower(),)])
               for w in ("CAT", "TRAIN")]  # fmt: skip
    red, blue = (Image.new("RGB", (160, 120), _COLORS[c]) for c in ("red", "blue"))
    probes.append(
        (
            [red, blue],
            "What are the colors of the first and the second image, in that order? "
            "Answer with two words.",
            [("red",), ("blue",)],
        )
    )
    # 1000 x 1400 pixels: 875 tiles, past the 32 x 32 position grid the tower interpolates.
    probes.append(([_circles(4, size=(1400, 1000))], count, [("4", "four")]))
    return probes
