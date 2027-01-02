# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from test_common.serve.app_factory import AggConfig
from test_common.serve.fakes import ScriptedOutput

from tensorrt_llm.executor.utils import RequestError, context_length_exceeded_message
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.llmapi.llm_args import (
    AutoDecodingConfig,
    CpConfig,
    MTPDecodingConfig,
    NGramDecodingConfig,
)
from tensorrt_llm.serve.chat_utils import parse_chat_messages_coroutines
from tensorrt_llm.serve.decision import openai as openai_decision
from tensorrt_llm.serve.decision import scoring
from tensorrt_llm.serve.decision.scoring import (
    GenerationLogitsReadout,
    PplxHeadReadout,
    ReadQuestion,
    _distribution,
)
from tensorrt_llm.serve.encode_batcher import InputTooLongError
from tensorrt_llm.serve.render import chat, pplx_decision
from tensorrt_llm.serve.render import decisions as render_decisions_mod
from tensorrt_llm.serve.render.decisions import (
    LargePromptEncodeGate,
    RenderedDecision,
    _read_labels,
    render_generation_decisions,
)
from tensorrt_llm.serve.render.pplx_decision import pplx_body
from tensorrt_llm.serve.render.resources import RenderResources

pytestmark = pytest.mark.cpu_only


def test_pplx_decider_constants_match_model_definition():
    from tensorrt_llm._torch.models.modeling_pplx_decider import (
        PPLX_DECIDER_ARCHITECTURE,
        PPLX_DECIDER_NUM_LABELS,
    )

    assert pplx_decision.PPLX_DECIDER_ARCHITECTURE == PPLX_DECIDER_ARCHITECTURE
    assert pplx_decision.PPLX_DECIDER_NUM_LABELS == PPLX_DECIDER_NUM_LABELS


def test_selected_logits_include_candidates_below_top_k():
    logits = torch.tensor([50.0, -3.0, 0.0, -2.0])
    assert _distribution(logits, [3, 1], 2) == pytest.approx([0.62245933, 0.37754067])
    assert _distribution(logits, [1, 3], 1e-250) == [0, 1]
    with pytest.raises(RuntimeError, match="non-finite"):
        _distribution(torch.tensor([0.0, torch.nan]), [0, 1], 1)


def test_pplx_noul_uses_checkpoint_order_and_json_encoding():
    question = ReadQuestion("noul", {"q": ["α", "β"]}, ["yes", "no"], [None, None])
    body, indices = pplx_body({"a": 1}, question, ["A", "B"])
    assert indices == [1, 0]
    assert body == (
        'State:\n{"a": 1}\n\nQuestion:\n{"q": ["α", "β"]}\n\nOptions:\n'
        "A: No / false\nB: Yes / true\n\nReturn only the letter code of the best option."
    )


def test_pplx_matches_reference_for_empty_and_omitted_fields():
    oa_choice = openai_decision.OpenAIChoiceQuestion(
        type="choice",
        instructions="Pick.",
        choices=[
            openai_decision.ChoiceOption(value="refund"),
            openai_decision.ChoiceOption(value=True, description="Send money back"),
        ],
    )
    body, indices = pplx_body("x", openai_decision.read_question(oa_choice), ["A", "B", "C"])
    assert indices == [0, 1]
    assert 'Options:\nA: "refund"\nB: true: Send money back\n\n' in body

    # System One preserves empty-string choice descriptions as "key: " (matching reference).
    so_choice = ReadQuestion("choice", "", ["billing", "sales"], ["", None])
    so_body, _ = pplx_body("x", so_choice, ["A", "B"])
    assert "Question:\nChoose the best matching option.\n\n" in so_body
    assert "Options:\nA: billing: \nB: sales\n\n" in so_body

    # Empty instructions and falsy noul descriptions ("", {}, []) fall back to reference defaults.
    for falsy in ("", {}, []):
        noul = ReadQuestion("noul", falsy, ["yes", "no"], [falsy, falsy])
        noul_body, noul_indices = pplx_body("x", noul, ["A", "B"])
        assert noul_indices == [1, 0]
        assert "Question:\nChoose the best matching option.\n\n" in noul_body
        assert "Options:\nA: No / false\nB: Yes / true\n\n" in noul_body


def _write_decision_checkpoint(model_dir, temperature=1.5):
    codes = [f"C{i}" for i in range(255)]
    config = {
        "attention_mode": "noncausal_full_attention",
        "pooling": "last",
        "codes": codes,
        "token_ids": list(range(255)),
        "temperature": temperature,
    }
    (model_dir / "decision_config.json").write_text(json.dumps(config))
    (model_dir / "readout.safetensors").write_bytes(b"")
    return config


def test_decision_reader_matches_the_loaded_model(serve_env, monkeypatch):
    generation = serve_env.build_openai_server(AggConfig())
    assert scoring.decision_reader(generation) == GenerationLogitsReadout(
        max_context=8192, max_prompt_tokens=8192
    )
    generation.generator.args.enable_chunked_prefill = True
    assert scoring.decision_reader(generation) == GenerationLogitsReadout()
    generation.generator.args.enable_chunked_prefill = False
    generation.generator.args.max_seq_len = 64
    for cp_size, expected_limit in ((1, 64), (2, 128)):
        generation.generator.args.context_parallel_size = cp_size
        assert scoring.decision_reader(generation) == GenerationLogitsReadout(
            max_context=expected_limit, max_prompt_tokens=expected_limit - 1
        )
    generation.generator.args.cp_config = CpConfig(cp_type="ULYSSES")
    assert scoring.decision_reader(generation) == GenerationLogitsReadout(
        max_context=64, max_prompt_tokens=63
    )
    # Both Ulysses limits count the full prompt on each rank.
    generation.generator.args.max_seq_len = 16384
    generation.generator.args.max_num_tokens = 8192
    assert scoring.decision_reader(generation) == GenerationLogitsReadout(
        max_context=8192, max_prompt_tokens=8192
    )

    assert (
        scoring.decision_reader(serve_env.build_openai_server(AggConfig(model_type="gpt_oss")))
        is None
    )
    assert (
        scoring.decision_reader(
            serve_env.build_openai_server(
                AggConfig(model_type="gpt_oss", env=(("DISABLE_HARMONY_ADAPTER", "1"),))
            )
        )
        is None
    )

    warning = Mock()
    monkeypatch.setattr(scoring.logger, "warning", warning)

    # Unsupported generation configurations are gated off at mount.
    generation.generator.args.speculative_config = MTPDecodingConfig()
    assert scoring.decision_reader(generation) is None
    generation.generator.args.speculative_config = AutoDecodingConfig()
    assert scoring.decision_reader(generation) is None
    generation.generator.args.speculative_config = NGramDecodingConfig(max_draft_len=4)
    assert scoring.decision_reader(generation) is not None
    generation.generator.args.speculative_config = None
    generation.generator.args.num_postprocess_workers = 2
    assert scoring.decision_reader(generation) is None
    generation.generator.args.num_postprocess_workers = 0
    generation.generator.args.max_beam_width = 2
    assert scoring.decision_reader(generation) is None
    generation.generator.args.max_beam_width = 1

    # Partially constructed servers without a tokenizer attribute are treated as unavailable.
    assert scoring.decision_reader(SimpleNamespace(use_harmony=False)) is None

    # Encoder-decoder and passthrough models are excluded even when they have a chat template.
    generation.model_config = SimpleNamespace(model_type="t5", is_encoder_decoder=True)
    assert scoring.decision_reader(generation) is None
    generation.model_config = None
    generation.generator._hf_model_config = SimpleNamespace(is_encoder_decoder=True)
    assert scoring.decision_reader(generation) is None
    generation.generator._hf_model_config = None
    generation.model_config = SimpleNamespace(model_type="llava_llama")
    warning.reset_mock()
    assert scoring.decision_reader(generation) is None
    assert any("input processor" in call.args[0] for call in warning.call_args_list)

    # Templates that drop plain-text user content or crash on plain-text assistant turns are
    # refused at mount time.
    generation.model_config = SimpleNamespace(model_type="llama")
    saved_template = generation.tokenizer.tokenizer.chat_template
    generation.tokenizer.tokenizer.chat_template = (
        "{% for m in messages %}[INST] "
        "{% for c in m['content'] if c is mapping %}{{ c['text'] }}{% endfor %}"
        " [/INST]{% endfor %}"
    )
    assert scoring.decision_reader(generation) is None
    generation.tokenizer.tokenizer.chat_template = (
        "{% for m in messages %}"
        "{% if m['role'] == 'assistant' %}{{ m['content'][0]['text'] + '</s>' }}"
        "{% else %}<|user|>{{ m['content'] }}{% endif %}"
        "{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    assert scoring.decision_reader(generation) is None
    generation.tokenizer.tokenizer.chat_template = (
        "{% for m in messages %}"
        "{% if m['role'] == 'assistant' %}{{ m['content'][0]['text'] }}"
        "{% else %}<|user|>{{ m['content'] }}{% endif %}"
        "{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    assert scoring.decision_reader(generation) is None
    generation.tokenizer.tokenizer.chat_template = saved_template

    # Muse Spark, non-HF tokenizers, incompatible template kwargs, and reasoning-only templates
    # are gated off at mount without crashing server startup.
    generation.model_config = SimpleNamespace(model_type="muse_spark")
    assert scoring.decision_reader(generation) is None
    generation.model_config = SimpleNamespace(model_type="llama")
    saved_tok = generation.tokenizer
    generation.tokenizer = SimpleNamespace(tokenizer=SimpleNamespace(vocab_size=100))
    assert scoring.decision_reader(generation) is None
    generation.tokenizer = saved_tok
    monkeypatch.setattr(
        render_decisions_mod,
        "_render_probe_sync",
        Mock(
            side_effect=TypeError(
                "apply_chat_template() got an unexpected keyword argument 'thinking'"
            )
        ),
    )
    assert scoring.decision_reader(generation) is None
    monkeypatch.setattr(
        render_decisions_mod,
        "_render_probe_sync",
        Mock(
            side_effect=ValueError("the chat template leaves reasoning open at the answer position")
        ),
    )
    assert scoring.decision_reader(generation) is None
    monkeypatch.undo()
    monkeypatch.setattr(scoring.logger, "warning", warning)

    embedding = serve_env.build_openai_server(AggConfig(role=ServerRole.EMBEDDING))
    assert scoring.decision_reader(embedding) is None
    model_dir = serve_env.tmp_dir / "model-llama"
    config = _write_decision_checkpoint(model_dir)
    embedding.generator._encoder_executor.pretrained_config = SimpleNamespace(
        architectures=["PplxDeciderForDecision"]
    )
    assert scoring.decision_reader(embedding) == PplxHeadReadout(config=config)

    warning.reset_mock()
    # The same checkpoint on the generation service has no decision head to read.
    assert scoring.decision_reader(generation) is None
    _write_decision_checkpoint(model_dir, temperature=0)
    assert scoring.decision_reader(embedding) is None
    first, second = (call.args[0] for call in warning.call_args_list)
    assert "trtllm-serve embeddings" in first
    assert "unsupported decision checkpoint configuration" in second
    assert "temperature" in second


@pytest.mark.asyncio
async def test_user_text_cannot_insert_model_control_tokens(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    controls = ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|im_end|>", "<think>"]
    controls += ["<｜User｜>", "[INST]"]
    markup = ["<tool_call>", "<|fim_prefix|>"]
    html_tag = "<td>"
    plain = "mug < 5 > 3"
    tokenizer.add_tokens(controls, special_tokens=True)
    tokenizer.add_tokens(["yes", "no", plain, "\\", html_tag, *markup])
    # A non-special added token referenced by the chat template or pipe-framed (<|...|>) is
    # escaped; unused plain markup such as Gemma HTML tags stays untouched.
    tokenizer.chat_template += "{% if false %}<tool_call>{% endif %}"
    controls += markup
    state = " ".join([plain, html_tag, *controls])
    questions = [
        ReadQuestion("noul", text, ["yes", "no"], [None, None]) for text in ("<think>", r"<\think>")
    ]
    rows = [
        row
        async for row in render_generation_decisions(
            RenderResources.from_server(server), state, questions
        )
    ]
    first, second = rows
    assert first.token_ids != second.token_ids
    for row in rows:
        assert tokenizer.convert_tokens_to_ids(plain) in row.token_ids
        assert tokenizer.convert_tokens_to_ids(html_tag) in row.token_ids
        assert set(row.token_ids).isdisjoint(tokenizer.convert_tokens_to_ids(controls))

    # Iterative prefix-trie control pattern handles long tokens and overlapping markers cleanly.
    long_marker = "<|" + "x" * 1500 + "|>"
    trie_tok = SimpleNamespace(
        get_added_vocab=lambda: {f"<|tok_{i}|>": i for i in range(1000)}
        | {"<|tok": 1000, "<|tok_extended|>": 1001, long_marker: 1002}
    )
    pattern = render_decisions_mod._control_pattern(trie_tok)
    assert pattern is not None
    assert render_decisions_mod._escape_text("<|tok_500|> <|tok", pattern) == r"<\|tok_500|> <\|tok"
    assert render_decisions_mod._escape_text(long_marker, pattern) == "<\\" + long_marker[1:]
    assert render_decisions_mod._escape_text("<a" * 50_000, pattern) == "<a" * 50_000


@pytest.mark.asyncio
async def test_state_is_escaped_once_across_questions(serve_env, monkeypatch):
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    tokenizer.add_tokens(["<think>"], special_tokens=True)
    tokenizer.add_tokens(["yes", "no", "\\"])
    original_format = render_decisions_mod._format_escaped
    state_calls = 0

    def counting_format(value, controls, *, compact=True):
        nonlocal state_calls
        if value == "shared <think> state":
            state_calls += 1
        return original_format(value, controls, compact=compact)

    monkeypatch.setattr(render_decisions_mod, "_format_escaped", counting_format)
    questions = [ReadQuestion("noul", f"Q{i}?", ["yes", "no"], [None, None]) for i in range(3)]
    rows = [
        row
        async for row in render_generation_decisions(
            RenderResources.from_server(server), "shared <think> state", questions
        )
    ]
    assert len(rows) == 3
    assert state_calls == 1


@pytest.mark.asyncio
async def test_template_probed_noul_casing_and_single_choice(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{% if message['role'] == 'assistant' %}"
        "<|assistant|>ok {{ message['content'] }}</s>"
        "{% else %}"
        "<|{{ message['role'] }}|>{{ message['content'] }}"
        "{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    tokenizer.add_tokens(["yes", "Yes", "no", "No", "A", "B"])
    ok_id = tokenizer.convert_tokens_to_ids("ok")
    yes_id = tokenizer.convert_tokens_to_ids("yes")
    cap_yes_id = tokenizer.convert_tokens_to_ids("Yes")
    no_id = tokenizer.convert_tokens_to_ids("no")
    cap_no_id = tokenizer.convert_tokens_to_ids("No")
    a_id = tokenizer.convert_tokens_to_ids("A")

    questions = [
        ReadQuestion("noul", "Was he on time?", ["yes", "no"], [None, None]),
        ReadQuestion("choice", "Pick.", ["only"], [None]),
    ]
    res = RenderResources.from_server(server)
    rows = [row async for row in render_generation_decisions(res, "He arrived late.", questions)]
    noul_row, choice_row = rows

    # Leading vocabulary marker "ok" moves into the prompt for both noul and 1-criterion choice.
    assert noul_row.token_ids[-1] == ok_id
    assert choice_row.token_ids[-1] == ok_id
    assert choice_row.label_ids == [a_id]
    assert noul_row.label_groups == [[yes_id, cap_yes_id], [no_id, cap_no_id]]

    # Logits strongly favor capitalized "No" while lowercase "yes" beats lowercase "no".
    logits = torch.full((1, len(tokenizer)), -20.0)
    logits[0, cap_no_id] = 10.0
    logits[0, yes_id] = 1.0
    logits[0, cap_yes_id] = -1.0
    logits[0, no_id] = -2.0
    logits[0, ok_id] = 0.0

    server.generator.script(ScriptedOutput())
    orig_generate = server.generator.generate_async

    def scripted_generate(*args):
        req = orig_generate(*args)
        req.outputs[0].generation_logits = logits
        req.cached_tokens = 3
        return req

    server.generator.generate_async = scripted_generate
    result = await scoring._generate_read(server, noul_row)
    assert result.probabilities[0] < 0.01
    assert result.probabilities[1] > 0.99
    assert result.label_mass is not None and result.label_mass > 0.99
    assert result.cached_tokens == 3


@pytest.mark.asyncio
async def test_generate_read_rejects_control_token_argmax(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    tokenizer.add_tokens(["<think>"], special_tokens=True)
    tokenizer.add_tokens(["yes", "no"])
    think_id = tokenizer.convert_tokens_to_ids("<think>")
    yes_id = tokenizer.convert_tokens_to_ids("yes")
    no_id = tokenizer.convert_tokens_to_ids("no")
    logits = torch.full((1, len(tokenizer)), -10.0)
    logits[0, think_id] = 12.0
    logits[0, yes_id] = 0.0
    logits[0, no_id] = 0.0

    server.generator.script(ScriptedOutput())
    orig_generate = server.generator.generate_async

    def scripted_generate(*args):
        req = orig_generate(*args)
        req.outputs[0].generation_logits = logits
        return req

    server.generator.generate_async = scripted_generate
    row = RenderedDecision([1, 2], [yes_id, no_id], None, label_groups=[[yes_id], [no_id]])
    markers = render_decisions_mod.control_marker_token_ids(tokenizer)
    with pytest.raises(scoring.DecisionControlTokenError, match="<think>"):
        await scoring._generate_read(server, row, control_markers=markers)

    # Generation-config and config.json EOS IDs are excluded from control markers, non-special
    # template-named openers (such as <seed:think>) are included while unused markup (<b>) is not,
    # and bool/malformed scalar values do not crash or strip unrelated token IDs.
    tokenizer.add_tokens(["<end_of_turn>"], special_tokens=True)
    tokenizer.add_tokens(["<cfg_eos>", "<custom:think>", "<seed:think>", "<b>"])
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    cfg_eos_id = tokenizer.convert_tokens_to_ids("<cfg_eos>")
    custom_think_id = tokenizer.convert_tokens_to_ids("<custom:think>")
    seed_think_id = tokenizer.convert_tokens_to_ids("<seed:think>")
    bold_id = tokenizer.convert_tokens_to_ids("<b>")
    tokenizer.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}"
        "{% if m['role'] == 'assistant' %}<cfg_eos>{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>"
        "{% if false %}<custom:think>{% endif %}{% endif %}"
    )
    server.generator._generation_config = SimpleNamespace(eos_token_id=True)
    server.generator._config_eos_token_id = False
    assert scoring._generator_eos_ids(server.generator) == frozenset()
    server.generator._generation_config = SimpleNamespace(eos_token_id=2.0)
    server.generator._config_eos_token_id = None
    assert scoring._generator_eos_ids(server.generator) == frozenset()
    server.generator._generation_config = None
    server.generator._config_eos_token_id = cfg_eos_id
    cfg_reader = scoring.decision_reader(server)
    assert isinstance(cfg_reader, GenerationLogitsReadout)
    assert cfg_reader.control_markers is not None
    assert cfg_eos_id not in cfg_reader.control_markers
    assert custom_think_id in cfg_reader.control_markers
    assert seed_think_id in cfg_reader.control_markers
    assert bold_id not in cfg_reader.control_markers

    # Driving a non-special template-named opener to argmax raises DecisionControlTokenError via read().
    custom_logits = torch.full((1, len(tokenizer)), -10.0)
    custom_logits[0, custom_think_id] = 12.0
    custom_logits[0, yes_id] = 0.0
    custom_logits[0, no_id] = 0.0
    server.generator.script(ScriptedOutput())

    def custom_generate(*args):
        req = orig_generate(*args)
        req.outputs[0].generation_logits = custom_logits
        return req

    server.generator.generate_async = custom_generate
    with pytest.raises(scoring.DecisionControlTokenError, match="<custom:think>"):
        await cfg_reader.read(server, row)

    server.generator._generation_config = SimpleNamespace(eos_token_id=[eot_id])
    server.generator._config_eos_token_id = None
    reader = scoring.decision_reader(server)
    assert isinstance(reader, GenerationLogitsReadout)
    assert reader.control_markers is not None
    assert think_id in reader.control_markers
    assert eot_id not in reader.control_markers

    # Driving an alternate EOS token to the top succeeds, and large common logit offsets stay exact.
    eot_logits = torch.full((1, len(tokenizer)), 1e8)
    eot_logits[0, eot_id] = 1e8 + 2.0
    server.generator.script(ScriptedOutput())

    def eot_generate(*args):
        req = orig_generate(*args)
        req.outputs[0].generation_logits = eot_logits
        return req

    server.generator.generate_async = eot_generate
    ok_res = await scoring._generate_read(server, row, control_markers=reader.control_markers)
    assert ok_res.label_mass is not None and 0.0 < ok_res.label_mass < 1.0

    # Four equal 1e8 logits with two labels must yield mass 0.5 (no FP32 logsumexp cancellation).
    shifted_logits = torch.full((1, 4), 1e8)
    server.generator.script(ScriptedOutput())

    def shifted_generate(*args):
        req = orig_generate(*args)
        req.outputs[0].generation_logits = shifted_logits
        return req

    server.generator.generate_async = shifted_generate
    server._logit_bias_vocab_size = lambda: 4
    shifted_row = RenderedDecision([1], [0, 1], None)
    shifted_res = await scoring._generate_read(server, shifted_row)
    assert shifted_res.label_mass == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_decision_template_kwargs_include_thinking_and_extension_overrides(
    serve_env, monkeypatch
):
    server = serve_env.build_openai_server(AggConfig())
    server.tokenizer.tokenizer.add_tokens(["yes", "no"])
    seen_kwargs = []

    async def capture_template(
        *, chat_template_kwargs=None, injected_chat_template_kwargs=None, **kw
    ):
        seen_kwargs.append(
            (dict(chat_template_kwargs or {}), list(injected_chat_template_kwargs or ()))
        )
        return "<|user|>x<|assistant|>"

    monkeypatch.setattr(chat, "async_apply_chat_template", capture_template)
    server.model_config = SimpleNamespace(model_type="minimax_m3")
    res = RenderResources.from_server(server)
    rows = [
        row
        async for row in render_generation_decisions(
            res, "x", [ReadQuestion("noul", "Q?", ["yes", "no"], [None, None])]
        )
    ]
    assert len(rows) == 1
    assert seen_kwargs[0][0] == {
        "enable_thinking": False,
        "thinking": False,
        "thinking_mode": "disabled",
    }
    assert "thinking_mode" in seen_kwargs[0][1]


@pytest.mark.asyncio
async def test_pair_labels_and_unresolvable_label_kind(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    pair_tokens = [f"A{c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"] + ["BA", "BB"]
    tokenizer.add_tokens(pair_tokens)
    names = [f"opt-{i}" for i in range(27)]
    q = ReadQuestion("choice", "Pick.", names, [None] * 27)
    rows = [
        row
        async for row in render_generation_decisions(
            RenderResources.from_server(server), "state", [q]
        )
    ]
    assert len(rows) == 1
    assert len(rows[0].label_ids) == 27
    assert len(set(rows[0].label_ids)) == 27

    # Score labels "0"-"9" are not in the fake vocab (map to <unk>), raising DecisionRequestError.
    score_q = ReadQuestion("score", "Rate.", ["0", "1"], ["low", "high"])
    with pytest.raises(scoring.DecisionRequestError, match="score") as raised:
        async for _ in render_generation_decisions(
            RenderResources.from_server(server), "state", [score_q]
        ):
            pass
    assert raised.value.index == 0


class MergingTokenizer:
    def get_added_vocab(self):
        return {}

    def encode(self, text, add_special_tokens=False):
        return {"p": [1], "pa": [1, 2], "pb": [3], "pc": [1, 2]}[text]


def test_labels_must_extend_the_actual_prompt_and_remain_distinct():
    assert _read_labels(MergingTokenizer(), "p", ["a"]) == ([1], [2])
    with pytest.raises(ValueError, match="distinct"):
        _read_labels(MergingTokenizer(), "p", ["a", "b"])
    with pytest.raises(ValueError, match="distinct"):
        _read_labels(MergingTokenizer(), "p", ["a", "c"])


@pytest.mark.asyncio
async def test_ready_questions_reach_backend_before_earlier_reads_finish(monkeypatch):
    server = SimpleNamespace()
    release = [asyncio.Event() for _ in range(3)]
    started = [asyncio.Event() for _ in release]
    finished = []

    async def render(*args, **kwargs):
        for i in range(len(release)):
            if i:
                await started[i - 1].wait()
            yield RenderedDecision([i], [1], None)

    async def read(server, row, **kwargs):
        i = row.token_ids[0]
        started[i].set()
        await release[i].wait()
        finished.append(i)
        if i:
            release[i - 1].set()
        return scoring.ReadResult([1.0], input_tokens=i)

    monkeypatch.setattr(scoring, "render_generation_decisions", render)
    monkeypatch.setattr(scoring, "_generate_read", read)
    release[-1].set()
    results = await asyncio.wait_for(
        scoring.score_decision_questions(
            server, GenerationLogitsReadout(), state="shared", questions=[]
        ),
        timeout=5,
    )
    assert finished == [2, 1, 0]
    assert [r.input_tokens for r in results] == [0, 1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reader", "prompt_len", "expect_request_error"),
    [
        (GenerationLogitsReadout(max_context=8, max_prompt_tokens=7), 8, True),
        (GenerationLogitsReadout(max_context=8, max_prompt_tokens=8), 9, True),
        (GenerationLogitsReadout(), 8, False),
    ],
    ids=["max-seq-len-bound", "max-num-tokens-bound", "unbounded"],
)
async def test_first_oversize_prompt_stops_rendering_later_questions(
    monkeypatch, reader, prompt_len, expect_request_error
):
    server = SimpleNamespace()
    rendered = []
    submitted = []

    async def render(*args, **kwargs):
        for i in range(200):
            rendered.append(i)
            yield RenderedDecision(list(range(prompt_len)), [1], None)

    async def read(server, row, **kwargs):
        submitted.append(row)
        raise ValueError("maximum context length")

    monkeypatch.setattr(scoring, "render_generation_decisions", render)
    monkeypatch.setattr(scoring, "_generate_read", read)
    with pytest.raises(ValueError, match="maximum context length") as raised:
        await scoring.score_decision_questions(server, reader, state="shared", questions=[])
    assert isinstance(raised.value, scoring.DecisionRequestError) is expect_request_error
    if expect_request_error:
        assert isinstance(raised.value, scoring.DecisionRequestError)
        assert raised.value.context_length is True
    assert rendered == [0]
    assert len(submitted) == int(not expect_request_error)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["render", "read"])
async def test_failure_stops_rendering_and_cancels_submitted_reads(monkeypatch, failure):
    server = SimpleNamespace()
    rendering = asyncio.Event()
    renderer_closed = asyncio.Event()
    read_cancelled = asyncio.Event()

    async def render(*args, **kwargs):
        try:
            yield RenderedDecision([0], [1], None)
            yield RenderedDecision([1], [1], None)
            rendering.set()
            if failure == "render":
                raise ValueError("invalid question")
            await asyncio.Future()
        finally:
            renderer_closed.set()

    async def read(server, row, **kwargs):
        if row.token_ids == [1]:
            await rendering.wait()
            raise ValueError("invalid question")
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            read_cancelled.set()
            raise

    monkeypatch.setattr(scoring, "render_generation_decisions", render)
    monkeypatch.setattr(scoring, "_generate_read", read)
    with pytest.raises(ValueError, match="invalid question"):
        await asyncio.wait_for(
            scoring.score_decision_questions(
                server,
                GenerationLogitsReadout(max_context=128, max_prompt_tokens=127),
                state="shared",
                questions=[],
            ),
            timeout=5,
        )
    assert renderer_closed.is_set()
    assert read_cancelled.is_set()


@pytest.mark.asyncio
async def test_trimming_chat_template_ignores_user_think_marker(serve_env, monkeypatch):
    server = serve_env.build_openai_server(AggConfig())
    server.tokenizer.tokenizer.add_tokens(["yes", "no"])

    async def trimmed_template(*, conversation, **_kwargs):
        return f"USER: {conversation[-1]['content'].strip()}\nASSISTANT: "

    monkeypatch.setattr(chat, "async_apply_chat_template", trimmed_template)
    questions = [ReadQuestion("noul", "Is it a tag?", ["yes", "no"], [None, None])]
    rows = [
        row
        async for row in render_generation_decisions(
            RenderResources.from_server(server), "\n<think>", questions
        )
    ]
    assert len(rows) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "exc", "is_request_error"),
    [
        ("generate", RequestError(context_length_exceeded_message(8, 9)), True),
        (
            "generate",
            RequestError("The prompt length (9.0) should not exceed max_num_tokens (8)"),
            True,
        ),
        ("generate", RequestError("executor fault"), False),
        ("pplx", InputTooLongError(context_length_exceeded_message(8, 9)), True),
    ],
    ids=[
        "generate-context-limit",
        "generate-max-num-tokens",
        "generate-fault",
        "pplx-input-too-long",
    ],
)
async def test_backend_context_errors_map_to_question_index(
    monkeypatch, backend, exc, is_request_error
):
    config = {"codes": ["A", "B"], "token_ids": [1, 2], "temperature": 1.0}
    reader = PplxHeadReadout(config=config) if backend == "pplx" else GenerationLogitsReadout()
    server = SimpleNamespace(encode_batcher=SimpleNamespace(submit=AsyncMock(side_effect=exc)))

    async def render(*args, **kwargs):
        yield RenderedDecision([0], [1, 2], [0, 1] if backend == "pplx" else None)
        yield RenderedDecision([1], [1, 2], [0, 1] if backend == "pplx" else None)

    async def generate_read(_server, row, **kwargs):
        if row.token_ids == [1]:
            raise exc
        return scoring.ReadResult([0.5, 0.5], input_tokens=1)

    if backend == "pplx":
        server.encode_batcher.submit.side_effect = [
            SimpleNamespace(logits=torch.tensor([0.0, 0.0])),
            exc,
        ]
        monkeypatch.setattr(scoring, "render_pplx_decisions", render)
    else:
        monkeypatch.setattr(scoring, "render_generation_decisions", render)
        monkeypatch.setattr(scoring, "_generate_read", generate_read)

    with pytest.raises((scoring.DecisionRequestError, RequestError)) as raised:
        await scoring.score_decision_questions(server, reader, state="shared", questions=[])
    assert isinstance(raised.value, scoring.DecisionRequestError) is is_request_error
    if is_request_error:
        assert isinstance(raised.value, scoring.DecisionRequestError)
        assert raised.value.context_length is True
        assert raised.value.index == 1
    else:
        assert raised.value is exc


@pytest.mark.asyncio
async def test_per_question_open_reasoning_and_probe_fallback(serve_env, monkeypatch):
    # A template that toggles reasoning on only when user text contains '/think' mounts cleanly
    # and rejects affected questions as DecisionRequestError (HTTP 400), not HTTP 500.
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    tokenizer.add_tokens(["yes", "no"])
    tokenizer.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>"
        "{% if '/think' in messages[-1]['content'] %}<think>\n{% endif %}{% endif %}"
    )
    reader = scoring.decision_reader(server)
    assert isinstance(reader, GenerationLogitsReadout)
    res = RenderResources.from_server(server)
    q = ReadQuestion("noul", "Is it a laptop?", ["yes", "no"], [None, None])
    with pytest.raises(scoring.DecisionRequestError, match="reasoning") as raised:
        async for _ in reader.render(res, "https://example.com/thinkpad", [q]):
            pass
    assert raised.value.index == 0

    # A template that strips /no_think from user text and closes <think></think> does not
    # falsely reject user evidence quoting <mm:think>.
    tokenizer.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] | replace('/no_think', '') }}"
        "{% endfor %}{% if add_generation_prompt %}<|assistant|><think></think>\n{% endif %}"
    )
    edited_rows = [
        row async for row in render_generation_decisions(res, "/no_think quote <mm:think>", [q])
    ]
    assert len(edited_rows) == 1

    # A runtime error during the assistant-turn label probe falls back instead of failing with 500.
    orig_render_messages = render_decisions_mod._render_messages

    async def fail_assistant_probe(res_arg, messages, *, add_generation_prompt):
        if not add_generation_prompt:
            raise ValueError("assistant turn unavailable")
        return await orig_render_messages(
            res_arg, messages, add_generation_prompt=add_generation_prompt
        )

    monkeypatch.setattr(render_decisions_mod, "_render_messages", fail_assistant_probe)
    rows = [row async for row in render_generation_decisions(res, "plain state", [q])]
    assert len(rows) == 1
    assert rows[0].label_groups == [
        [tokenizer.convert_tokens_to_ids("yes")],
        [tokenizer.convert_tokens_to_ids("no")],
    ]


@pytest.mark.asyncio
async def test_decision_prompts_stay_text_when_the_template_spells_an_added_label(serve_env):
    # A decision prompt spells its labels. When "yes" and "no" are added tokens that the chat
    # template also spells whole, the chat route encodes their spellings in client text as text,
    # which leaves only token ids; decision reads need the prompt as text and escape client text
    # themselves, so they render as they do with a template that does not spell the labels.
    plain = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    spelled = plain + "{% if false %}{{ 'Reply yes or no.' }}{% endif %}"
    q = ReadQuestion("noul", "Is it a laptop?", ["yes", "no"], [None, None])
    rows = {}
    for name, template in (("plain", plain), ("spelled", spelled)):
        server = serve_env.build_openai_server(AggConfig())
        tokenizer = server.tokenizer.tokenizer
        tokenizer.add_tokens(["yes", "no"])
        tokenizer.chat_template = template
        res = RenderResources.from_server(server)
        reader = scoring.decision_reader(server)
        rows[name] = [row async for row in reader.render(res, "A ThinkPad, yes.", [q])]
    assert len(rows["plain"]) == 1
    assert rows["spelled"] == rows["plain"]

    # The chat route still encodes those spellings as text on the same tokenizer and template.
    conversation, media, counts, *_ = parse_chat_messages_coroutines(
        [{"role": "user", "content": "Is that a yes?"}],
        res.hf_config,
        res.multimodal_server_config,
        resolve_media=False,
    )
    await media
    marked = await chat.render_conversation(
        res, conversation=conversation, mm_placeholder_counts=counts, add_generation_prompt=True
    )
    assert marked.text is None
    assert marked.token_ids
    unmarked = await chat.render_conversation(
        res,
        conversation=conversation,
        mm_placeholder_counts=counts,
        add_generation_prompt=True,
        control_tokens_as_text=False,
    )
    assert unmarked.text == marked.template_text


@pytest.mark.asyncio
async def test_prompt_token_limit_short_circuits_before_label_discovery(serve_env, monkeypatch):
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    tokenizer.add_tokens(["A", "B", "C", "D"])
    server.generator.args.max_seq_len = 40
    server.generator.args.max_num_tokens = 40
    reader = scoring.decision_reader(server)
    assert isinstance(reader, GenerationLogitsReadout)
    res = RenderResources.from_server(server)

    # Warm the label probe cache once.
    choice_q = ReadQuestion("choice", "Pick.", ["c0", "c1", "c2", "c3"], [None] * 4)
    warm = [row async for row in reader.render(res, "hi", [choice_q])]
    assert len(warm) == 1 and len(warm[0].label_ids) == 4

    # A whitespace-heavy prompt whose actual token count fits must NOT be falsely rejected.
    whitespace_ok = [row async for row in reader.render(res, " " * 2000 + "hi", [choice_q])]
    assert len(whitespace_ok) == 1

    # An oversize prompt fails right after the single prompt encode, before any per-label encodes.
    encode_calls = 0
    orig_encode = tokenizer.encode

    def counting_encode(*args, **kwargs):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(tokenizer, "encode", counting_encode)
    huge_state = " ".join(["hello"] * 60)
    with pytest.raises(scoring.DecisionRequestError, match="maximum context length") as raised:
        async for _ in reader.render(res, huge_state, [choice_q]):
            pass
    assert raised.value.context_length is True
    assert raised.value.index == 0
    assert encode_calls == 1

    # Same post-encode short-circuit on the PPLX path.
    encode_calls = 0
    pplx_reader = PplxHeadReadout(
        config={"codes": ["A", "B", "C", "D"], "token_ids": [1, 2, 3, 4], "temperature": 1.0},
        max_input_tokens=40,
        control_pattern_ready=True,
    )
    with pytest.raises(scoring.DecisionRequestError, match="maximum context length") as pplx_err:
        async for _ in pplx_reader.render(res, huge_state, [choice_q]):
            pass
    assert pplx_err.value.context_length is True
    assert pplx_err.value.index == 0
    assert encode_calls == 1


@pytest.mark.asyncio
async def test_large_prompt_encode_gate_releases_on_worker_exit():
    gate = LargePromptEncodeGate(max_concurrent=2, min_chars=10)
    small = await gate.run("short", lambda x: x + "!", "ok")
    assert small == "ok!"

    large_text = "x" * 11
    entered_1 = threading.Event()
    entered_2 = threading.Event()
    entered_3 = threading.Event()
    release_1 = threading.Event()
    release_2 = threading.Event()

    def block_worker(entered: threading.Event, release: threading.Event, tag: str) -> str:
        entered.set()
        assert release.wait(timeout=5.0)
        return tag

    t1 = asyncio.create_task(gate.run(large_text, block_worker, entered_1, release_1, "w1"))
    t2 = asyncio.create_task(gate.run(large_text, block_worker, entered_2, release_2, "w2"))
    await asyncio.to_thread(entered_1.wait, 5.0)
    await asyncio.to_thread(entered_2.wait, 5.0)
    assert entered_1.is_set() and entered_2.is_set()

    # A third large prompt waits while both slots are held.
    t3 = asyncio.create_task(gate.run(large_text, lambda: (entered_3.set(), "w3")[1]))
    await asyncio.sleep(0)
    assert not entered_3.is_set()

    # Cancelling t1 propagates CancelledError immediately, but the slot remains held until w1 exits.
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1
    for _ in range(5):
        await asyncio.sleep(0)
    assert not entered_3.is_set()

    # Once w1 finishes, its slot is released and t3 runs to completion.
    release_1.set()
    assert await asyncio.wait_for(t3, timeout=5.0) == "w3"
    assert entered_3.is_set()

    release_2.set()
    assert await asyncio.wait_for(t2, timeout=5.0) == "w2"
