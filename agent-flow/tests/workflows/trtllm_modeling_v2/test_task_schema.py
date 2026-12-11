# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Modeling-v2 task schema behavior and regression checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from agent_flow.workflows.trtllm_modeling_v2 import cli
from agent_flow.workflows.trtllm_modeling_v2.operators import tree_anchors
from agent_flow.workflows.trtllm_modeling_v2.run.validation import contract as contract_mod
from agent_flow.workflows.trtllm_modeling_v2.spec import derive, task_schema
from agent_flow.workflows.trtllm_modeling_v2.spec.task_schema import load_and_validate_task_yaml

from .conftest import SCRATCH


def _valid_spec(tmp_path) -> dict:
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    return {
        "checkpoint_path": str(checkpoint),
        "arch": "sm_103",
        "parallel": "tp1",
        "trtllm_repo_path": str(repo),
        "environment": {
            "kind": "local",
            "python": "/usr/bin/python3",
            "env": {"TRTLLM_MODELING_V2": "require", "TMPDIR": "/scratch/tmp"},
        },
        "accuracy": {
            "reference_yaml": "tests/integration/defs/accuracy/references/gsm8k.yaml",
        },
    }


def _write(tmp_path, spec) -> str:
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return str(path)


def test_every_problem_is_batched_into_one_message(tmp_path):
    spec = _valid_spec(tmp_path)
    del spec["arch"]
    del spec["environment"]
    spec["checkpoint_path"] = "/definitely/not/here"
    spec["accuracy"]["serve"] = {"enabled": False}
    spec["accuracy"]["score_pattern"] = "accuracy: [0-9.]+"
    spec["accuracy"]["benchmark"] = "gsm8k"
    spec["accuracy"]["benchmark_members"] = "tp1"
    spec["accuracy"]["timeout"] = 3600
    spec["accuracy"]["disagg"] = {"test": "tests/x.py::test_a"}
    spec["accuracy"]["boot"] = {"timeout": 60}
    spec["verification"] = {
        "core": {"serve": {"enabled": False, "max_tokens": True, "prompt": " "}}
    }
    with pytest.raises(task_schema.TaskSchemaError) as excinfo:
        task_schema.load_and_validate_task_yaml(_write(tmp_path, spec))
    message = str(excinfo.value)
    for expected in (
        "arch",
        "environment",
        "non-existent path",
        "verification.core.serve.max_tokens",
        "verification.core.serve.prompt",
        "'accuracy.score_pattern' is no longer read",
        "'accuracy.boot.timeout' is no longer read",
        "'accuracy.benchmark' is no longer read",
        "'accuracy.benchmark_members' is no longer read",
        "'accuracy.timeout' is no longer read",
        "'accuracy.serve' is no longer read",
        "'accuracy.disagg' is no longer read",
    ):
        assert expected in message


def test_a_misspelled_key_is_refused_with_its_spelling_at_any_depth(tmp_path):
    # A misspelled `features` must not silently build core only.
    spec = _valid_spec(tmp_path) | {"feature": ["mtp"]}
    spec["accuracy"]["model_keyy"] = "org/model"
    with pytest.raises(task_schema.TaskSchemaError) as excinfo:
        task_schema.load_and_validate_task_yaml(_write(tmp_path, spec))
    assert "unknown key 'feature'" in str(excinfo.value)
    assert "did you mean 'features'" in str(excinfo.value)
    assert "did you mean 'accuracy.model_key'" in str(excinfo.value)


def test_source_restriction_is_not_a_supported_production_task_option(tmp_path):
    spec = _valid_spec(tmp_path)
    spec["source_embargo"] = []
    with pytest.raises(task_schema.TaskSchemaError, match="unknown key 'source_embargo'"):
        task_schema.load_and_validate_task_yaml(_write(tmp_path, spec))
    # The flow has no tuning stage: a perf block is refused with why.
    del spec["source_embargo"]
    spec["perf"] = {"enabled": True}
    with pytest.raises(task_schema.TaskSchemaError, match="'perf' is not read: the flow has no"):
        task_schema.load_and_validate_task_yaml(_write(tmp_path, spec))


def test_the_target_segments_are_package_names_and_the_architecture_one_names_sm(tmp_path):
    spec = _valid_spec(tmp_path)
    spec["target"] = {"arch_segment": "sm_10x", "parallel_segment": "default"}
    assert load_and_validate_task_yaml(_write(tmp_path, spec))["target"]["arch_segment"] == "sm_10x"
    spec["target"] = {"arch_segment": "gb300", "parallel_segment": "Default"}
    with pytest.raises(task_schema.TaskSchemaError) as excinfo:
        load_and_validate_task_yaml(_write(tmp_path, spec))
    message = str(excinfo.value)
    assert "'target.arch_segment' names the architectures" in message
    assert "'target.parallel_segment' is a Python package directory name" in message


DISAGG_LAUNCHER = tree_anchors.ANCHORS["disagg_launcher"].hint


def _checkpoint(root: Path) -> Path:
    path = root / "newmodel"
    path.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": ["NewModelForCausalLM"],
        "_name_or_path": "org/newmodel",
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "num_experts": 16,
        "max_position_embeddings": 32768,
        "num_nextn_predict_layers": 1,
        "vision_config": {"model_type": "vit"},
    }
    (path / "config.json").write_text(json.dumps(config))
    return path


def _site(root: Path, **changes) -> Path:
    repo = root / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    (root / "spool").mkdir(exist_ok=True)
    site = {
        "trtllm_repo_path": str(repo),
        "environment": {
            "kind": "session_spool",
            "python": "/opt/venv/bin/python",
            "spool": str(root / "spool"),
            "env": {"TMPDIR": SCRATCH, "CLAUDE_CODE_TMPDIR": SCRATCH},
        },
        "device": {"arch": "sm_100"},
        "defaults": {"members": ["tp1", "tep4", "dep4"]},
        **changes,
    }
    path = root / "site.yaml"
    path.write_text(yaml.safe_dump(site))
    return path


def _derive(root: Path, goal: str | None = None, *, clean: bool = False, **site) -> Path:
    return cli._derive_spec(
        _checkpoint(root), _site(root, **site), root / "ws", goal=goal, clean=clean
    )


def test_native_mistral_metadata_drives_intake_and_model_loading(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.checks import check_config
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import preflight

    checkpoint = tmp_path / "Mistral-Large"
    checkpoint.mkdir()
    native = {
        "dim": 6144,
        "n_layers": 72,
        "n_heads": 64,
        "n_kv_heads": 8,
        "kv_lora_rank": 512,
        "lerope": True,
        "dsa": {"fp8_kv_cache": True},
        "moe": {"num_experts": 128},
        "mtp": {"n_layers": 3},
        "vision_encoder": {},
        "quantization_config": {"quant_algo": "MIXED_PRECISION"},
    }
    path = checkpoint / "params.json"
    path.write_text(json.dumps(native))
    facts = derive.inspect_checkpoint(checkpoint)
    assert (facts.architecture, facts.draft_len, facts.towers, facts.kv_cache_quant_algo) == (
        "MistralLarge4ForCausalLM",
        3,
        ("vision_config",),
        "FP8",
    )
    assert preflight.check_checkpoint(checkpoint)["num_experts"] == 128
    result = derive.derive_spec(
        checkpoint, yaml.safe_load(_site(tmp_path).read_text()), derive.parse_goal("tp1")
    )
    assert result.llm_api_options and all(
        v["checkpoint_format"] == "mistral" for v in result.llm_api_options.values()
    )
    assert (
        check_config._unit_options({"checkpoint_path": str(checkpoint)}, "core")[
            "checkpoint_format"
        ]
        == "mistral"
    )
    with pytest.raises(ValueError, match="requires checkpoint_format: mistral"):
        check_config.checkpoint_options(
            {"checkpoint_path": str(checkpoint)}, {"checkpoint_format": "hf"}
        )
    native["dim"] = 0
    path.write_text(json.dumps(native))
    with pytest.raises(preflight.PreflightError, match="positive integer"):
        preflight.check_checkpoint(checkpoint)
    (checkpoint / "config.json").write_text("{}")
    assert preflight.check_checkpoint(checkpoint) == {}
    assert not derive.inspect_checkpoint(checkpoint).native_mistral


def test_a_drafter_shipped_in_mtp_config_is_a_dspark_drafter(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import preflight

    checkpoint = _checkpoint(tmp_path)
    config = json.loads((checkpoint / "config.json").read_text())
    del config["num_nextn_predict_layers"]
    # As Inkling-2-Mini declares the drafter it ships in mtp.safetensors.
    config["mtp_config"] = {
        "num_hidden_layers": 3,
        "block_size": 8,
        "markov_head_type": "rnn_hidden",
    }
    (checkpoint / "config.json").write_text(json.dumps(config))
    facts = derive.inspect_checkpoint(checkpoint)
    assert (facts.speculator, facts.draft_len) == ("dspark", 7)
    result = derive.derive_spec(
        checkpoint, yaml.safe_load(_site(tmp_path).read_text()), derive.parse_goal("tp1")
    )
    assert result.spec["features"] == ["dspark", "multimodal"]
    assert result.llm_api_options["dspark"]["speculative_config"] == {
        "decoding_type": "DSpark",
        "max_draft_len": 7,
    }
    task = {"checkpoint_path": str(checkpoint), "parallel": "tp1"}
    preflight.check_checkpoint_fit({**task, "features": ["dspark"]}, 1)
    with pytest.raises(preflight.SpecInconsistencyError, match="build dspark, not mtp"):
        preflight.check_checkpoint_fit({**task, "features": ["mtp"]}, 1)
    del config["mtp_config"]
    (checkpoint / "config.json").write_text(json.dumps(config))
    with pytest.raises(preflight.SpecInconsistencyError, match="config.json states none"):
        preflight.check_checkpoint_fit({**task, "features": ["dspark"]}, 1)


def test_the_goal_overrides_what_the_checkpoint_and_the_site_say(tmp_path):
    goal = (
        "-mtp multimodal:smoke tp1 dep4 isl=1024 osl=256 arch=sm_103 disagg@dep4 kv=bf16/fp8 "
        "concurrency=8/256"
    )
    site = dict(
        device={"arch": "sm_100", "gpus_per_node": 4},
        defaults={"disagg": {"env": {"LLM_MODELS_ROOT": "/models"}}},
    )
    # The node id is named beside the tree's disaggregated launcher: asked for until it is found.
    with pytest.raises(derive.DeriveError, match="existing disaggregated-serving pytest node"):
        _derive(tmp_path, goal, **site)
    launcher = tmp_path / "repo" / DISAGG_LAUNCHER
    launcher.parent.mkdir(parents=True)
    launcher.write_text("def launch_disaggregated_llm(config):\n    pass\n")
    with pytest.raises(derive.DeriveError, match="existing disaggregated-serving pytest node"):
        _derive(tmp_path, goal, clean=True, **site)
    launcher.write_text("def test_hop():\n    pass\n")
    site["defaults"]["disagg"]["pytest"] = f"{DISAGG_LAUNCHER}::test_hop"
    path = _derive(tmp_path, goal, clean=True, **site)
    spec = load_and_validate_task_yaml(path)
    assert spec["features"] == ["multimodal", "disagg"] and spec["arch"] == "sm_103"
    assert spec["profile"] == {"default": "standard", "multimodal": "smoke"}
    # The CI files are owed while one unit is standard, not by a smoke or bringup run.
    from agent_flow.workflows.trtllm_modeling_v2.run.validation.completion import ci_waiver

    assert ci_waiver(spec) == ""
    assert ci_waiver({**spec, "profile": "bringup"}) == "not owed by the bringup profile"
    # disagg where the goal puts it; its test lays its two engines out on dep4's node.
    assert spec["members"] == {"default": ["tp1", "dep4"], "disagg": ["dep4"]}
    assert "coverage" not in spec
    # The first KV dtype is every gate's; each other one a variant judged against core's score.
    assert "--kv_cache_dtype=fp8" not in spec["runtime"]["extra_flags"]
    assert spec["variants"]["kv_fp8"]["gates"] == ["accuracy"]
    assert spec["variants"]["kv_fp8"]["llm_api_options"] == {"kv_cache_config": {"dtype": "fp8"}}
    assert spec["verification"]["disagg"]["e2e"] == {
        "env": {"LLM_MODELS_ROOT": "/models"},
        "pytest": f"{DISAGG_LAUNCHER}::test_hop",
    }
    assert "--max_seq_len=1280" in spec["runtime"]["extra_flags"]
    # The batch holds the goal's concurrency, whatever the default says.
    assert "--max_batch_size=256" in spec["runtime"]["extra_flags"]


def test_a_goal_that_names_its_features_gets_those_and_what_derive_cannot_know_is_asked(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    config = json.loads((checkpoint / "config.json").read_text())
    del config["_name_or_path"]
    (checkpoint / "config.json").write_text(json.dumps(config))
    with pytest.raises(derive.DeriveError) as excinfo:
        cli._derive_spec(
            checkpoint, _site(tmp_path), tmp_path / "ws", goal="multimodal", clean=False
        )
    assert "accuracy.model_key" in str(excinfo.value)
    spec = yaml.safe_load((tmp_path / "ws" / derive.SPEC_FILENAME).read_text())
    assert "perf" not in spec
    # The checkpoint's drafter is left out: the goal names its features and not it.
    assert spec["features"] == ["multimodal"]
    assert "features (left out)" in (tmp_path / "ws" / derive.REPORT_FILENAME).read_text()
    with pytest.raises(derive.DeriveError, match="kv= is named once"):
        derive.parse_goal("kv=fp8 kv=nvfp4")


@pytest.mark.parametrize(
    "block, entry",
    [
        ("acceptance", {"mpt": 2.5}),  # a misspelt unit: its floor would never be applied
        ("acceptance", {"min_prompts": 32}),  # a key that is gone
        ("boot", {"mpt": {"max_tokens": 64}}),
        ("boot", {"default": {"max_tokens": 64}}),  # read under acceptance only
    ],
)
def test_a_unit_entry_under_acceptance_or_boot_names_a_unit_of_the_spec(tmp_path, block, entry):
    spec = _valid_spec(tmp_path)
    spec["features"] = ["mtp"]
    spec["accuracy"][block] = entry
    with pytest.raises(task_schema.TaskSchemaError, match="names no unit or variant of this spec"):
        load_and_validate_task_yaml(_write(tmp_path, spec))
    spec["accuracy"][block] = (
        {"mtp": next(iter(entry.values()))} if block == "boot" else {"mtp": 2.5}
    )
    load_and_validate_task_yaml(_write(tmp_path, spec))


def test_a_spec_that_says_nothing_of_block_reuse_leaves_it_off(tmp_path):
    spec = load_and_validate_task_yaml(_write(tmp_path, _valid_spec(tmp_path)))
    assert spec["runtime"]["kv_cache_reuse"] is False
    # So its core is gated as a derived spec's is: one e2e test, its boot prompts and benchmark.
    contract = contract_mod.compile_contract(spec, world_size=4)
    assert [check.key for check in contract.checks] == ["core:e2e@tp1"]


def test_core_keeps_reuse_and_chunking_off_and_each_named_one_is_its_own_variant(tmp_path):
    spec = load_and_validate_task_yaml(
        _derive(tmp_path, "chunked_prefill prefix_reuse kv=bf16/fp8 chunk=256 concurrency=1/128")
    )
    runtime = spec["runtime"]
    assert runtime["cuda_graph"] and runtime["overlap_scheduler"]
    assert not runtime["chunked_prefill"] and not runtime["kv_cache_reuse"]
    core = yaml.safe_load(Path(spec["accuracy"]["llm_api_options"]["core"]).read_text())
    assert core["kv_cache_config"]["enable_block_reuse"] is False
    assert core["enable_chunked_prefill"] is False and "max_num_tokens" not in core
    variants = spec["variants"]
    assert set(variants) == {"kv_fp8", "chunked", "reuse"}
    assert variants["chunked"]["llm_api_options"] == {
        "enable_chunked_prefill": True,
        "max_num_tokens": 256,
    }
    assert variants["reuse"]["llm_api_options"] == {"kv_cache_config": {"enable_block_reuse": True}}
    # Each changes one non-core feature, gated by its benchmark alone.
    assert all(v["unit"] == "core" and v["gates"] == ["accuracy"] for v in variants.values())
    report = (tmp_path / "ws" / derive.REPORT_FILENAME).read_text()
    # The batch the spec carries, raised to the concurrency, not the default it started from.
    assert "| `workload.max_batch_size` | concurrency | `128` |" in report
    with pytest.raises(derive.DeriveError):
        derive.parse_goal("chunked_prefill:smoke")


@pytest.mark.parametrize(
    "weights_gib, layout",
    [(100, (2, 1)), (300, (4, 1)), (500, (4, 2)), (None, None)],
)
def test_the_disaggregated_test_takes_one_node_unless_its_two_engines_do_not_fit(
    weights_gib, layout
):
    weights = None if weights_gib is None else weights_gib * 2**30
    assert derive.disagg_layout(weights, 277, 4) == layout


def test_quantized_core_has_one_kv_dtype_source_and_structural_hybrid_hints(tmp_path):
    spec = yaml.safe_load(_derive(tmp_path, "kv=fp8/nvfp4").read_text())
    assert not any(flag.startswith("--kv_cache_dtype") for flag in spec["runtime"]["extra_flags"])
    options = yaml.safe_load(Path(spec["accuracy"]["llm_api_options"]["core"]).read_text())
    assert options["kv_cache_config"]["dtype"] == "fp8"
    assert derive.hybrid_marker({"architectures": ["Unseen"], "linear_num_value_heads": 32})
    assert derive.hybrid_marker(
        {"text_config": {"layer_types": ["linear_attention", "full_attention"]}}
    )
    assert derive.hybrid_marker({"architectures": ["Unseen"]}) is None


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        ("GptOssForCausalLM", "gpt_oss"),
        ("Qwen4ExpForConditionalGeneration", "qwen4_exp"),
        ("Qwen3_5ForConditionalGeneration", "qwen3_5"),
        ("Inkling2ForConditionalGeneration", "inkling2"),
    ],
)
def test_derive_family_strips_conditional_generation_and_lm_suffixes(
    architecture: str, expected: str
) -> None:
    assert task_schema.derive_family(architecture) == expected


def test_derive_keeps_partial_deployment_for_schema_validation(tmp_path: Path) -> None:
    partial = {"context": "/site/ctx.yaml", "generation": "/site/gen.yaml"}
    questions: list[str] = []
    entry = derive._disagg({"disagg": partial}, {}, lambda *args: args[1], questions)
    assert not questions and entry == {"deployment": partial}
    spec = yaml.safe_load(_site(tmp_path).read_text())
    for key in ("defaults", "device"):
        spec.pop(key)
    spec.update(
        checkpoint_path=str(_checkpoint(tmp_path)),
        arch="sm_100",
        parallel="tp1",
        features=["disagg"],
        accuracy={"model_key": "org/newmodel"},
        verification={"disagg": {"e2e": entry}},
    )
    with pytest.raises(task_schema.TaskSchemaError, match="deployment.config"):
        task_schema.load_and_validate_task_yaml(_write(tmp_path, spec))


def _family_test(repo: Path, target: str, body: str) -> None:
    """A family accuracy test module of ``repo``'s ``newmodel`` family, and the routing to it."""
    routing = repo / "tensorrt_llm/_torch/modeling_v2/models/newmodel/routing.py"
    routing.parent.mkdir(parents=True, exist_ok=True)
    routing.write_text('@routes("NewModelForCausalLM")\ndef route(): ...\n')
    test = repo / f"tests/integration/defs/accuracy/modeling_v2/newmodel/{target}/test_accuracy.py"
    test.parent.mkdir(parents=True, exist_ok=True)
    test.write_text(body)


_CHAT = """
class TestOne:
    EXTRA_EVALUATOR_KWARGS = dict(apply_chat_template=True, fewshot_as_multiturn=True)
    GSM8K_MAX_OUTPUT_LEN = 4096

    def test_gsm8k(self, mocker):
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", self.GSM8K_MAX_OUTPUT_LEN)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS, {"scores_filter": "exact_match,flexible-extract"})
        GSM8K("m").evaluate(llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
"""


def test_derive_scores_as_the_familys_accuracy_test_and_says_what_it_cannot_carry(tmp_path):
    _family_test(tmp_path / "repo", "newmodel_a__sm_100__tp1", _CHAT)
    spec_path = _derive(tmp_path, "tp1 -spec -multimodal")
    accuracy = yaml.safe_load(spec_path.read_text())["accuracy"]
    assert accuracy["evaluator_kwargs"] == {
        "apply_chat_template": True,
        "fewshot_as_multiturn": True,
    }
    report = (spec_path.parent / derive.REPORT_FILENAME).read_text()
    assert "an output budget of 4096 tokens" in report
    assert "`exact_match,flexible-extract`" in report and "## Check before trusting" in report


def test_derive_copies_no_protocol_when_the_familys_tests_disagree_or_the_site_names_one(
    tmp_path,
):
    repo = tmp_path / "repo"
    _family_test(repo, "newmodel_a__sm_100__tp1", _CHAT)
    # Another test of the family scores GSM8K with accuracy_core's defaults.
    _family_test(
        repo, "newmodel_b__sm_100__tp1", "def test_gsm8k():\n    GSM8K('m').evaluate(llm)\n"
    )
    spec_path = _derive(tmp_path, "tp1 -spec -multimodal")
    assert "evaluator_kwargs" not in yaml.safe_load(spec_path.read_text())["accuracy"]
    assert "different evaluator settings" in (spec_path.parent / derive.REPORT_FILENAME).read_text()
    site = {"accuracy": {"protocol": {"chat_template": True}}}
    spec_path = _derive(tmp_path, "tp1 -spec -multimodal", clean=True, defaults=site)
    accuracy = yaml.safe_load(spec_path.read_text())["accuracy"]
    assert accuracy["evaluator_kwargs"] == {"apply_chat_template": True}


def test_derive_recognizes_embedded_dfly_drafter_in_composite_checkpoint(tmp_path):
    from agent_flow.workflows.trtllm_modeling_v2.run.startup import preflight

    ckpt = tmp_path / "hy4f"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "model_type": "hy_v4_flash",
                "dfly_num_hidden_layers": 5,
                "dfly_mask_token_id": 120009,
                "dfly_target_kv_layers": [25, 29, 33, 37, 41],
                "text_config": {
                    "num_hidden_layers": 42,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 32,
                    "n_routed_experts": 512,
                    "quantization_config": {
                        "quant_method": "fp8",
                        "weight_block_size": [128, 128],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    facts = derive.inspect_checkpoint(ckpt)
    assert facts.speculator == "dflash" and facts.draft_len == 5
    result = derive.derive_spec(
        ckpt,
        yaml.safe_load(_site(tmp_path).read_text()),
        derive.parse_goal("tep4 model_key=tencent/Hy4-flash-FP8"),
    )
    assert result.spec["features"] == ["dflash"]
    assert result.llm_api_options["dflash"]["speculative_config"] == {
        "decoding_type": "DFlash",
        "max_draft_len": 5,
        "mask_token_id": 120009,
        "target_layer_ids": [25, 29, 33, 37, 41],
    }
    task = {"checkpoint_path": str(ckpt), "parallel": "tep4"}
    preflight.check_checkpoint_fit({**task, "features": ["dflash"]}, 4)
    with pytest.raises(preflight.SpecInconsistencyError, match="build dflash, not mtp"):
        preflight.check_checkpoint_fit({**task, "features": ["mtp"]}, 4)
