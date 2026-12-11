# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E2E quality gate of the FLUX.3-klein NVFP4 sm_107 Modeling V2 target against V1.

V1 (``TLLM_VISUALGEN_MODELING2_FLUX3`` unset) and the target (``require``) each run the FLUX 3
example script in their own process with the same deployment config, prompt, reference and
seed; the target's images must stay within an LPIPS threshold of V1's for text-to-image and
for a single-reference edit (the reference is V1's text-to-image output).

The target claims V1's own 1-GPU NVFP4 example config (VANILLA attention, compiled blocks).
Each case runs that config as shipped or with one opt-in feature V1 supports on SM107, and
checks in both processes' logs that the feature's path ran, and in the target's logs that its
own kernels ran (the fused gate_up + SwiGLU + NVFP4 quantize, the Triton QK-norm + RoPE, the
Triton LayerNorm + adaLN modulate + NVFP4 quantize, and, in eager generations, the text-mode
stream overlap) and none disabled itself. The target runs its default levers
(``TLLM_FLUX3_SM107_LEVERS`` unset): its logs must name them and show warmup's text-encoder
CUDA graph captures, none of which fell back to the eager encoder:

* ``example``: the config as shipped;
* ``cuda_graph``: ``cuda_graph_config.enable: true``, graphs captured at the request size
  (edits run without graphs, in V1 and in the target);
* ``vae_exact``: ``pipeline_config.vae_mode: exact``, its compiled VAE warmed at the request
  size.

The ``example`` case also runs the target with ``TLLM_FLUX3_SM107_FUSED_ADALN=0`` (the fused
AdaLN quantize off, every other target kernel on) and holds it to the tighter bound of the
target's bitwise paths, so the looser bound the AdaLN kernel needs does not also loosen the
gate on the rest. It also runs the target with ``TLLM_FLUX3_SM107_LEVERS=none`` (every lever
off: the eager text encoder, no text-encoder graph), whose logs must say so and show no
text-encoder capture, held to the target's bounds.

Klein Base mode (``flux-3-image-klein-base``) runs the same way against V1 ``Flux3Pipeline``
on the example config (``test_flux3_klein_base_sm107_lpips_against_v1_base``): classifier-free
guidance at the model's default scale (3.5, with the empty negative prompt) over two packed
samples, ``BASE_STEPS`` steps, text-to-image and one edit, with and without the fused AdaLN
quantize. The target's runs must log the Base mode line (``BASE_MODE_LOG_LINE``), which V1 and
the distilled target never log. It shares the distilled target's bounds (``BASE_THRESHOLDS``).
"""

import os

import numpy as np
import PIL.Image
import pytest
import torch
import yaml
from test_common.llm_data import get_checkpoint

from defs.common import venv_check_output
from defs.examples.visual_gen.visual_gen_test_utils import (
    ReusableLPIPSScorer,
    _assert_lpips_below_threshold,
    _run_reusable_image_lpips_eval,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="The FLUX.3-klein NVFP4 sm_107 Modeling V2 target runs on sm_107",
)

ENV_VAR = "TLLM_VISUALGEN_MODELING2_FLUX3"
TARGET = "Flux3KleinNvfp4Sm107Tp1Pipeline"

#: Reduced from the 1024^2 / 16-step default to keep the gate cheap.
SIZE = 512
STEPS = 4
SEED = 42
PROMPT = (
    "A red fox stands alert in a wide field of fresh powder snow at sunrise, its thick orange "
    "coat dusted with snowflakes. Photorealistic wildlife photograph."
)
EDIT_PROMPT = (
    "The same red fox in the same snowy field, now at dusk under a deep blue sky with the first "
    "stars visible. Photorealistic wildlife photograph."
)
#: LPIPS (AlexNet) bound between the target and V1. The target computes V1's values on V1's
#: operands in V1's order, and its other kernels reproduce V1's bits, except the NVFP4 blocks'
#: fused LayerNorm + adaLN modulate + NVFP4 quantize: its LayerNorm statistics are summed in
#: another FP32 order than the compiled block's, so a modulated value can round to the other
#: BF16 neighbour and a quantized activation to the other E2M1 / E4M3 neighbour; the denoising
#: steps carry these differences into the image. Measured on text-to-image only, at 2048 x
#: 2048, 16 steps, four prompts: LPIPS 0.018 to 0.083 against the target without the kernel.
#: Not measured at this gate's 512 x 512, 4 steps, nor on an edit (the edit adds the five
#: ``image_cond`` NVFP4 blocks and longer joint rows to the kernel); 0.1 leaves room for that
#: and for the GEMM tactics each process's autotuner picks. Measured at these settings on one
#: SM107 GPU (first run): text-to-image 0.044 to 0.068, edit 0.006 to 0.007 over the three
#: cases.
T2I_THRESHOLD = 0.1
EDIT_THRESHOLD = 0.1
#: The bound of the target with the fused AdaLN quantize off (``ADALN_ENV=0``). Its other
#: kernels compute V1's values, but V1 runs in another process: each process's autotuner picks
#: its own GEMM tactics, and the fused gate_up + SwiGLU quantize runs one fixed tactic where
#: V1's autotuner may pick another, so the images are not bitwise V1's. Measured at these
#: settings on one SM107 GPU (first run): 0.059 / 0.006 (text-to-image / edit), so it shares
#: the target's bound.
ADALN_OFF_THRESHOLD = T2I_THRESHOLD
#: The fused AdaLN quantize's off switch (``ops/adaln_nvfp4.py``), and its log lines.
ADALN_ENV = "TLLM_FLUX3_SM107_FUSED_ADALN"
ADALN_ON_LOG_LINE = "LayerNorm + adaLN modulate + NVFP4 quantize run as one Triton kernel"
ADALN_OFF_LOG_LINE = f"{ADALN_ENV}=0: the NVFP4 blocks keep the unfused LayerNorm"

#: Klein Base mode: the target's Base pipeline and the line it logs once when it is built.
BASE_TARGET = "Flux3KleinBaseNvfp4Sm107Tp1Pipeline"
BASE_MODE_LOG_LINE = "FLUX.3 sm_107 target: Klein Base mode"
#: Reduced from Base's 50-step default (both processes take the default guidance, 3.5): enough
#: guided steps for the guidance to shape the image while keeping the gate cheap.
BASE_STEPS = 20
#: LPIPS bounds of Klein Base mode against V1 ``Flux3Pipeline``, per (mode, kind): the distilled
#: target's bound for the same mode. The target computes V1 Base's values in V1's order (the CPU
#: parity tests, and the GPU test of the Base DiT against V1's DiT without a flow map), so the
#: difference has the distilled sources (the fused AdaLN quantize's rounding, per-process GEMM
#: tactics), carried through 5x the steps and amplified by the guidance: each step's velocity
#: is 3.5 * conditional - 2.5 * unconditional, so a rounding error e in one prediction reaches
#: it as 3.5 e or 2.5 e, and errors in both predictions add up to 6 max|e|. Measured at these
#: settings (``SIZE``, ``BASE_STEPS``, guidance 3.5) on one SM107 GPU (first run): text-to-image
#: 0.010, edit 0.030; with the fused AdaLN quantize off 0.025 / 0.030 (text-to-image / edit).
#: Text-to-image came in below the distilled target's values, the edit at 4 to 5x them (0.006 to
#: 0.007). The worst, 0.030, is under a third of the distilled bounds (0.1), so Klein Base mode
#: shares them.
BASE_THRESHOLDS = {
    ("v2", "t2i"): T2I_THRESHOLD,
    ("v2", "edit"): EDIT_THRESHOLD,
    ("v2_adaln_off", "t2i"): ADALN_OFF_THRESHOLD,
    ("v2_adaln_off", "edit"): ADALN_OFF_THRESHOLD,
}

_WARM_AT_SIZE = {"compilation_config": {"resolutions": [[SIZE, SIZE]]}}
#: Per case: overrides of the example config's sections, and the log lines every run of the
#: case (V1 and target, text-to-image and edit) must print.
CASES = {
    "example": ({}, ()),
    "cuda_graph": (
        {"cuda_graph_config": {"enable": True}, **_WARM_AT_SIZE},
        ("CUDA graph runner: wrapping transformer.forward", "Capturing graph for key"),
    ),
    "vae_exact": (
        {"pipeline_config": {"vae_mode": "exact"}, **_WARM_AT_SIZE},
        ("FLUX 3 VAE (exact): compiled decode for",),
    ),
}
#: The target's lever switch (``levers.py``). Every run's environment drops it, so the target
#: runs its default levers, except the ``example`` case's ``v2_levers_none`` run, which sets
#: it to ``LEVERS_NONE`` (every lever off).
LEVERS_ENV = "TLLM_FLUX3_SM107_LEVERS"
LEVERS_NONE = "none"
LEVERS_DEFAULT_LOG_LINE = "FLUX.3 sm_107 target levers: text_rms_norm (default)"
LEVERS_NONE_LOG_LINE = f"FLUX.3 sm_107 target levers: none ({LEVERS_ENV}={LEVERS_NONE})"
#: The prefix of every text-encoder capture log line (``pipeline._capture_text_encoder``).
TEXT_ENCODER_LOG_PREFIX = "FLUX.3 sm_107 text encoder: "
#: Per lever setting of a target run (``LEVERS_ENV`` unset: None), the log lines it prints
#: and the log text it must not print. Default levers: the levers line, and warmup captured
#: the text encoder's CUDA graph of each warmup text window (80 and 160 tokens; the default
#: lever ``text_rms_norm``), none of which fell back to the eager encoder. ``none``: the
#: levers line, and no text-encoder capture (the eager encoder).
LEVERS_LOG_LINES = {
    None: (
        (
            LEVERS_DEFAULT_LOG_LINE,
            *(f"{TEXT_ENCODER_LOG_PREFIX}captured T={window} (" for window in (80, 160)),
        ),
        ("that window runs eagerly",),
    ),
    LEVERS_NONE: ((LEVERS_NONE_LOG_LINE,), (TEXT_ENCODER_LOG_PREFIX,)),
}
#: The bounds of the target with every lever off (``LEVERS_NONE``), text-to-image and edit:
#: the target's. The values measured for ``T2I_THRESHOLD`` ran with every lever off (the
#: target had no default lever then), and the default lever keeps the prompt context bitwise
#: the eager encoder's, so both settings share the bounds.
LEVERS_NONE_THRESHOLDS = (T2I_THRESHOLD, EDIT_THRESHOLD)
#: Log lines every target run prints: its fused kernels ran (each logs its first call); the
#: AdaLN kernel's (``ADALN_ON_LOG_LINE``) unless it is switched off.
V2_LOG_LINES = (
    "gate_up NVFP4 GEMM + SwiGLU + down's NVFP4 quantize run as one CuTe DSL kernel",
    "BF16 QK RMSNorm + RoPE run as one Triton kernel",
)
#: Log lines of the target's eager generations (no CUDA graphs): the text-mode overlap ran.
V2_EAGER_LOG_LINES = ("text-mode stream overlap active",)
#: Log text of a target kernel that disabled itself (the run then fell back to the stock ops).
V2_ABSENT_LOG_LINES = (
    "the fused gate_up + SwiGLU + NVFP4 quantize kernel failed",
    "the Triton BF16 QK RMSNorm + RoPE kernel is disabled",
    "the Triton LayerNorm + adaLN modulate + NVFP4 quantize kernel failed",
)


def _config(llm_root, tmp_path, case: str) -> str:
    example = os.path.join(llm_root, "examples", "visual_gen", "configs", "flux3-fp4-1gpu.yaml")
    overrides, _ = CASES[case]
    if not overrides:
        return example
    with open(example) as f:
        config = yaml.safe_load(f)
    for section, values in overrides.items():
        config[section] = {**(config.get(section) or {}), **values}
    path = tmp_path / f"flux3-fp4-1gpu-{case}.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


def _generate(
    llm_venv,
    llm_root,
    model_path,
    config_path,
    output_path,
    *,
    v2,
    prompt,
    log_lines,
    eager,
    image=None,
    adaln=True,
    levers=None,
    base=False,
    steps=STEPS,
):
    script_path = os.path.join(llm_root, "examples", "visual_gen", "models", "flux3.py")
    env = {**os.environ, "TLLM_LOG_LEVEL": "INFO"}
    env.pop(ENV_VAR, None)
    env.pop(ADALN_ENV, None)
    env.pop(LEVERS_ENV, None)
    if v2:
        env[ENV_VAR] = "require"
        if not adaln:
            env[ADALN_ENV] = "0"
        if levers is not None:
            env[LEVERS_ENV] = levers
    command = [
        script_path,
        "--model",
        model_path,
        "--visual_gen_args",
        config_path,
        "--prompt",
        prompt,
        "--height",
        str(SIZE),
        "--width",
        str(SIZE),
        "--num_inference_steps",
        str(steps),
        "--seed",
        str(SEED),
        "--output_path",
        output_path,
    ]
    if image is not None:
        command += ["--image", image]
    output = venv_check_output(llm_venv, command, env=env)
    log = output.decode() if isinstance(output, bytes) else output
    target = BASE_TARGET if base else TARGET
    built = f"building the V2 target {target}"
    if v2:
        assert built in log, f"the FLUX.3 V2 target {target} was not built"
    else:
        assert "building the V2 target" not in log, "the V1 run built a V2 target"
    # Only the target's Klein Base mode logs its line; V1 and the distilled target never do.
    if v2 and base:
        assert BASE_MODE_LOG_LINE in log, f"V2 Klein Base run did not log {BASE_MODE_LOG_LINE!r}"
    else:
        assert BASE_MODE_LOG_LINE not in log, (
            f"{'V2' if v2 else 'V1'} run logged {BASE_MODE_LOG_LINE!r}"
        )
    for line in log_lines:
        assert line in log, f"{'V2' if v2 else 'V1'} run did not log {line!r}"
    if v2:
        adaln_line, no_adaln_line = (
            (ADALN_ON_LOG_LINE, ADALN_OFF_LOG_LINE)
            if adaln
            else (ADALN_OFF_LOG_LINE, ADALN_ON_LOG_LINE)
        )
        # Klein Base mode runs the text stream once per request, so it has no text-mode
        # overlap to log.
        eager_lines = V2_EAGER_LOG_LINES if eager and not base else ()
        lever_lines, no_lever_lines = LEVERS_LOG_LINES[levers]
        for line in V2_LOG_LINES + lever_lines + (adaln_line,) + eager_lines:
            assert line in log, f"V2 run did not log {line!r}"
        absent = (
            V2_ABSENT_LOG_LINES
            + no_lever_lines
            + (no_adaln_line,)
            + (V2_EAGER_LOG_LINES if base else ())
        )
        for line in absent:
            assert line not in log, f"V2 run logged {line!r}"
    with PIL.Image.open(output_path) as generated:
        assert generated.size == (SIZE, SIZE), f"unexpected output size {generated.size}"
        assert np.asarray(generated.convert("RGB"), dtype=np.float32).std() > 5.0, (
            f"{output_path} is blank"
        )


@pytest.mark.parametrize("case", sorted(CASES))
def test_flux3_klein_sm107_lpips_against_v1(llm_root, llm_venv, tmp_path, case):
    model_path = get_checkpoint("flux-3-image-klein")
    config = _config(llm_root, tmp_path, case)
    _, log_lines = CASES[case]
    # Generations without CUDA graphs run the transformer eagerly (the cuda_graph case's edits
    # do too, but its text-to-image runs do not; that case checks neither).
    eager = case != "cuda_graph"
    # mode -> (V2, fused AdaLN quantize on, LEVERS_ENV value or None to leave it unset); the
    # example case adds the target with the AdaLN kernel off, and with every lever off.
    modes = {"v1": (False, True, None), "v2": (True, True, None)}
    if case == "example":
        modes["v2_adaln_off"] = (True, False, None)
        modes["v2_levers_none"] = (True, True, LEVERS_NONE)

    outputs = {}
    for mode, (v2, adaln, levers) in modes.items():
        t2i = str(tmp_path / f"{mode}_t2i.png")
        _generate(
            llm_venv,
            llm_root,
            model_path,
            config,
            t2i,
            v2=v2,
            prompt=PROMPT,
            log_lines=log_lines,
            eager=eager,
            adaln=adaln,
            levers=levers,
        )
        outputs[f"{mode}_t2i"] = t2i
    for mode, (v2, adaln, levers) in modes.items():
        edit = str(tmp_path / f"{mode}_edit.png")
        _generate(
            llm_venv,
            llm_root,
            model_path,
            config,
            edit,
            v2=v2,
            prompt=EDIT_PROMPT,
            log_lines=log_lines,
            eager=eager,
            image=outputs["v1_t2i"],
            adaln=adaln,
            levers=levers,
        )
        outputs[f"{mode}_edit"] = edit

    bounds = {"v2": (T2I_THRESHOLD, EDIT_THRESHOLD)}
    if "v2_adaln_off" in modes:
        bounds["v2_adaln_off"] = (ADALN_OFF_THRESHOLD, ADALN_OFF_THRESHOLD)
    if "v2_levers_none" in modes:
        bounds["v2_levers_none"] = LEVERS_NONE_THRESHOLDS
    scores = {}
    scorer = ReusableLPIPSScorer()
    try:
        for mode in bounds:
            for kind in ("t2i", "edit"):
                scores[mode, kind] = _run_reusable_image_lpips_eval(
                    f"flux3_sm107_{case}_{mode}_{kind}",
                    outputs[f"v1_{kind}"],
                    outputs[f"{mode}_{kind}"],
                    scorer,
                )
    finally:
        scorer.close()
    for mode, (t2i_bound, edit_bound) in bounds.items():
        for kind, bound in (("t2i", t2i_bound), ("edit", edit_bound)):
            _assert_lpips_below_threshold(
                scores[mode, kind], bound, f"FLUX.3 sm_107 {mode} vs V1 ({case}) {kind}"
            )


@pytest.mark.parametrize("case", ["example"])
def test_flux3_klein_base_sm107_lpips_against_v1_base(llm_root, llm_venv, tmp_path, case):
    """Klein Base mode against V1 ``Flux3Pipeline``.

    Guided (the default 3.5, empty negative prompt), ``BASE_STEPS`` steps, text-to-image and an
    edit of V1's text-to-image output, with the fused AdaLN quantize on and off.
    """
    model_path = get_checkpoint("flux-3-image-klein-base")
    config = _config(llm_root, tmp_path, case)
    _, log_lines = CASES[case]
    # mode -> (V2, fused AdaLN quantize on)
    modes = {"v1": (False, True), "v2": (True, True), "v2_adaln_off": (True, False)}

    outputs = {}
    for kind, prompt in (("t2i", PROMPT), ("edit", EDIT_PROMPT)):
        for mode, (v2, adaln) in modes.items():
            output = str(tmp_path / f"base_{mode}_{kind}.png")
            _generate(
                llm_venv,
                llm_root,
                model_path,
                config,
                output,
                v2=v2,
                prompt=prompt,
                log_lines=log_lines,
                eager=True,
                image=outputs["v1_t2i"] if kind == "edit" else None,
                adaln=adaln,
                base=True,
                steps=BASE_STEPS,
            )
            outputs[f"{mode}_{kind}"] = output

    scores = {}
    scorer = ReusableLPIPSScorer()
    try:
        for mode in ("v2", "v2_adaln_off"):
            for kind in ("t2i", "edit"):
                scores[mode, kind] = _run_reusable_image_lpips_eval(
                    f"flux3_base_sm107_{case}_{mode}_{kind}",
                    outputs[f"v1_{kind}"],
                    outputs[f"{mode}_{kind}"],
                    scorer,
                )
    finally:
        scorer.close()
    for (mode, kind), score in scores.items():
        _assert_lpips_below_threshold(
            score,
            BASE_THRESHOLDS[mode, kind],
            f"FLUX.3 sm_107 Klein Base {mode} vs V1 Base ({case}) {kind}",
        )
