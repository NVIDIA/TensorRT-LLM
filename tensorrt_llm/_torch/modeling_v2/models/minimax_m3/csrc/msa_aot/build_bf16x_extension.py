# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Build the MSA BF16X / E4M3X sparse-prefill forward (fmha_sm100_prefill_bf16x) ahead of time.

The package compiles it on first use (its jit.py, JitSpec) with torch.utils.cpp_extension.load; this
runs the same build at build time, without loading the library (torch_extension_aot.py), for the one spec the
MiniMax-M3.1 targets serve: the E4M3 data path as the E4M3X transcription, block-scale shift 0, the packed-FP16 dequant,
sm_107a. The library lands where the package's jit.py AOT loader looks for it.
usage: build_bf16x_extension.py <prefill_bf16x dir> <CUTLASS root> <output dir> <build dir> [VARIANT]

VARIANT "persist" builds the persistent variant of the same spec (FMHA_SM100_PREFILL_BF16X_PERSIST=1: one CTA per SM
claiming the work items in schedule order; byte-identical partials), which the package's jit.py loads by
PERSIST_MODULE. "fp8p" and "fp8p_persist" build the FP8-partials forwards (FMHA_SM100_PREFILL_BF16X_FP8_PARTIALS=1:
E4M3 split partials, per-item and persistent) with their combine (combine_partials.cu) and the split-free cold-chunk
forward (splitfree_attention.cu), loaded by FP8P_MODULE and FP8P_PERSIST_MODULE for callers that pass
fp8_partials=True to run_prefill.
"""

import shutil
import sys
from pathlib import Path

import jinja2
from torch_extension_aot import build_extension

ARCH = "107a"
SHIFT = 0
# JitSpec(target_arch="107a", block_scale_shift=0, dequant_mode="fp16", data_path="e4m3").module_name with E4M3X on.
MODULE = "_fmha_sm100_prefill_attention_bf16x_e4m3x_shift0_fp16_107a"
PERSIST_MODULE = "_fmha_sm100_prefill_attention_bf16x_e4m3x_persist_shift0_fp16_107a"
FP8P_MODULE = "_fmha_sm100_prefill_attention_bf16x_e4m3x_fp8p_shift0_fp16_107a"
FP8P_PERSIST_MODULE = "_fmha_sm100_prefill_attention_bf16x_e4m3x_fp8p_persist_shift0_fp16_107a"
# VARIANT -> (module, extra defines)
VARIANTS = {
    "": (MODULE, []),
    "persist": (PERSIST_MODULE, ["-DFMHA_SM100_PREFILL_BF16X_PERSIST=1"]),
    "fp8p": (FP8P_MODULE, ["-DFMHA_SM100_PREFILL_BF16X_FP8_PARTIALS=1"]),
    "fp8p_persist": (
        FP8P_PERSIST_MODULE,
        ["-DFMHA_SM100_PREFILL_BF16X_PERSIST=1", "-DFMHA_SM100_PREFILL_BF16X_FP8_PARTIALS=1"],
    ),
}
# JitSpec._template_params for the E4M3 data path.
TEMPLATE_PARAMS = dict(q_heads_per_kv=16, head_dim=128, page_size=128, q_stages=8, score_stages=2)


def flags(cuda_home: Path, variant: list[str]):
    """JitSpec._load_arguments for that spec (keep in sync with prefill_bf16x/jit.py)."""
    shift = f"-DFMHA_SM100_PREFILL_BF16X_BLOCK_SCALE_SHIFT={SHIFT}"
    e4m3x = "-DFMHA_SM100_PREFILL_BF16X_E4M3X=1"
    return dict(
        extra_cflags=["-O3", "-DNDEBUG", "-std=c++20", shift, e4m3x, *variant],
        extra_cuda_cflags=[
            "-O3",
            "-DNDEBUG",
            "-lineinfo",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-static-global-template-stub=false",
            "-Xptxas=-O3",
            f"-gencode=arch=compute_{ARCH},code=sm_{ARCH}",
            shift,
            "-DFMHA_SM100_PREFILL_BF16X_HAS_QMUL4=0",
            "-DFMHA_SM100_PREFILL_BF16X_SM107=1",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100",
            e4m3x,
            *variant,
        ],
        extra_ldflags=["-lcuda", f"-Wl,-rpath,{cuda_home / 'lib64'}"],
    )


def main() -> None:
    package, cutlass, output, build = (Path(p) for p in sys.argv[1:5])
    variant = sys.argv[5] if len(sys.argv) > 5 else ""
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant!r}; one of {sorted(VARIANTS)}")
    module, defines = VARIANTS[variant]
    fp8p = "-DFMHA_SM100_PREFILL_BF16X_FP8_PARTIALS=1" in defines
    csrc = package / "csrc"
    build.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    template = jinja2.Template(
        (csrc / "templates/prefill_attention_inst.cu.jinja").read_text(encoding="utf-8")
    )
    (build / "prefill_attention_inst.cu").write_text(
        template.render(**TEMPLATE_PARAMS), encoding="utf-8"
    )
    import torch.utils.cpp_extension as ext

    library = build_extension(
        name=module,
        sources=[
            str(csrc / "api/prefill_attention_api.cpp"),
            str(csrc / "api/prefill_attention_binding.cpp"),
            str(csrc / "api/locality_domains.cu"),
            str(build / "prefill_attention_inst.cu"),
            *(
                [str(csrc / "api/combine_partials.cu"), str(csrc / "api/splitfree_attention.cu")]
                if fp8p
                else []
            ),
        ],
        extra_include_paths=[
            str(csrc / "api"),
            str(csrc / "include"),
            str(cutlass / "include"),
            str(cutlass / "tools/util/include"),
        ],
        build_directory=build,
        with_cuda=True,
        **flags(Path(ext.CUDA_HOME), defines),
    )
    shutil.copy2(library, output / library.name)


if __name__ == "__main__":
    main()
