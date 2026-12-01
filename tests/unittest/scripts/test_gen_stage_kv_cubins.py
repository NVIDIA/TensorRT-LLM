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
"""CPU-only checks of the stage-KV cubin generator (scripts/trtllm_gen_fmha_stage_kv/gen_stage_kv_cubins.py).

They read repository files only.
"""

from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.cpu_only


def _stage_kv_generator() -> ModuleType:
    """scripts/trtllm_gen_fmha_stage_kv/gen_stage_kv_cubins.py as a module (stdlib imports only at module level)."""
    import importlib.util

    path = (
        Path(__file__).resolve().parents[3]
        / "scripts/trtllm_gen_fmha_stage_kv/gen_stage_kv_cubins.py"
    )
    if not path.is_file():
        pytest.skip("needs the repository sources")
    spec = importlib.util.spec_from_file_location("gen_stage_kv_cubins", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage_kv_cubins_match_the_kernel_inputs_they_were_built_against() -> None:
    """The kernel inputs hash recorded in every header block matches the current inputs.

    The stage-KV cubins are compiled against the trtllm-gen kernel headers and launched with parameters the
    runner sets up from KernelParams / KernelTraits / FmhaOptions: a change to any of them needs a regeneration
    (scripts/trtllm_gen_fmha_stage_kv/gen_stage_kv_cubins.py), which records their hash in every header block.
    """
    import re

    gen = _stage_kv_generator()
    names = {p.relative_to(gen.EXPORT_DIR).as_posix() for p in gen.kernel_input_files()}
    assert {"KernelParams.h", "KernelParamsDecl.h", "KernelTraits.h", "FmhaOptions.h"} <= names
    assert any(name.startswith("trtllm/dev/") for name in names)
    recorded = re.findall(r"// Kernel inputs sha256: ([0-9a-f]{64})", gen.META_HEADER.read_text())
    expected = gen.kernel_inputs_sha256()
    with open(gen.CUBIN_DIR / "kernelMetaInfo.h") as f:
        version = re.search(r'#define TLLM_GEN_VERSION "([^"]*)"', f.read(1 << 16))
    assert recorded and set(recorded) == {expected}, (
        f"{gen.META_HEADER.name} records kernel inputs {sorted(set(recorded))} but the current ones hash to "
        f"{expected} (trtllm-gen {version.group(1) if version else 'unknown'}): the stage-KV cubins are stale. "
        "Regenerate them on an SM100 and an SM103 GPU with scripts/trtllm_gen_fmha_stage_kv/gen_stage_kv_cubins.py "
        "(command in its docstring)."
    )


@pytest.mark.parametrize("touched", ["KernelTraits.h", "FmhaOptions.h", "trtllm/dev/Utils.h"])
def test_stage_kv_kernel_inputs_hash_covers_the_parameter_setup(
    tmp_path: Path, touched: str
) -> None:
    """Editing KernelTraits.h, FmhaOptions.h or a device header changes the recorded hash (not only KernelParams)."""
    import shutil

    gen = _stage_kv_generator()
    export = tmp_path / "export"
    for path in gen.kernel_input_files():
        dst = export / path.relative_to(gen.EXPORT_DIR)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst)
    before = gen.kernel_inputs_sha256(export)
    assert before == gen.kernel_inputs_sha256()
    with open(export / touched, "a") as f:
        f.write("\n")
    assert gen.kernel_inputs_sha256(export) != before, (
        f"changing {touched} does not change the hash"
    )


def test_stage_kv_regeneration_keeps_other_page_sizes_and_drops_stale_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A regeneration replaces only its own header blocks and drops the archives no entry references.

    A regeneration for one page size replaces only that configuration's header blocks of its SM, and deletes
    the SM's archives no entry references any more (CMake links every archive in cubin/).
    """
    gen = _stage_kv_generator()
    cubin = tmp_path / "cubin"
    cubin.mkdir()
    monkeypatch.setattr(gen, "CUBIN_DIR", cubin)
    monkeypatch.setattr(gen, "META_HEADER", cubin / "kernelMetaInfoStageKv.h")
    monkeypatch.setattr(gen, "kernel_inputs_sha256", lambda: "0" * 64)

    def kernel(sm: int, page: int, sched: str) -> tuple[str, str, str]:
        stem = (
            f"FmhaSm{sm}aKernel_QkvE4m3OBfloat16H256PagedKvCausalP{page}{sched}ContextStageKv256E4"
        )
        (cubin / f"{stem}.cubin.tar.zst").write_bytes(b"x")
        decl = f"extern unsigned char const {stem}_cubin[];\nextern unsigned int const {stem}_cubin_len;\n"
        return stem, decl, f"{{ 256, {{ /* {stem} */ }} }},\n"

    p64 = gen.config_key(256, 64, 256)
    p32 = gen.config_key(256, 32, 256)
    persistent64, d1, e1 = kernel(103, 64, "Persistent")
    static64, d2, e2 = kernel(103, 64, "Static")
    gen.write_header(103, p64, d1 + d2, e1 + e2)
    other_sm, d3, e3 = kernel(100, 64, "Static")
    gen.write_header(100, p64, d3, e3)
    static32, d4, e4 = kernel(103, 32, "Static")
    keep = gen.write_header(103, p32, d4, e4)
    assert keep == {persistent64, static64, static32}
    assert gen.remove_stale_archives(103, keep) == []
    text = gen.META_HEADER.read_text()
    for stem in (persistent64, static64, static32, other_sm):
        assert f"{stem}_cubin[]" in text and f"/* {stem} */" in text

    # Regenerate page size 64 on SM103: only the persistent kernel is selected now.
    keep = gen.write_header(103, p64, d1, e1)
    assert keep == {persistent64, static32}
    assert gen.remove_stale_archives(103, keep) == [cubin / f"{static64}.cubin.tar.zst"]
    text = gen.META_HEADER.read_text()
    assert static64 not in text and static32 in text and other_sm in text
    assert sorted(p.name for p in cubin.glob("*.tar.zst")) == sorted(
        f"{s}.cubin.tar.zst" for s in (persistent64, static32, other_sm)
    )
