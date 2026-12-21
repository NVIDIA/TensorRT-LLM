# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Build the optional GVR_V2_Fused package from the TensorRT-LLM checkout."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_kernels import prepare

_ROOT = Path(__file__).resolve().parent
_SOURCE = "tensorrt_llm/_torch/attention/kernels/blackwell/throwaway_topk"


def build(output: Path, source_root: Path = _ROOT.parents[1]) -> None:
    """Publish a complete package without writing into the original kernel tree."""
    package = output / "tllm_gvr_v2_fused"
    if package.exists():
        raise FileExistsError(f"Use a new output directory. {package} already exists.")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        prepare(source_root / _SOURCE, stage / "_kernels")
        for name in (
            "NOTICE",
            "prefill.py",
            "compact.py",
            "guard.py",
            "filter.py",
            "filter_kernel.py",
        ):
            shutil.copyfile(_ROOT / name, stage / name)
        shutil.copyfile(source_root / "LICENSE", stage / "LICENSE")
        (stage / "__init__.py").write_text(
            "from .prefill import clear_cache, graph_stats, make, prefill_topk\n"
        )
        for module in stage.rglob("*.py"):
            compile(module.read_bytes(), str(module), "exec")
        stage.rename(package)
    print(f"Built {package}. Add {output} to PYTHONPATH on each worker.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Parent directory for the package"
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=_ROOT.parents[1],
        help="TensorRT-LLM checkout containing LICENSE and tensorrt_llm",
    )
    args = parser.parse_args()
    build(args.output.resolve(), args.source_root.resolve())
