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
"""FlashInfer NVCC launcher. Ninja runs this file directly with an isolated Python interpreter."""

import os
import shlex
import subprocess  # nosec B404
import sys

# Cache only the release options used by FlashInfer. Pass unknown options, including
# response files and forwarded compiler flags, directly to NVCC.
_RELEASE_OPTIONS = {
    "--generate-dependencies-with-compile",
    "-MF",
    "-ccbin",
    "-isystem",
    "--compiler-options=-fPIC",
    "--expt-relaxed-constexpr",
    "-static-global-template-stub=false",
    "-use_fast_math",
    "-Xfatbin=-compress-all",
    "--compress-mode=size",
    "-O3",
    "-c",
    "-o",
}


def _cacheable(compiler: str, args: list[str]) -> bool:
    if (
        os.environ.get("TRTLLM_FLASHINFER_CCACHE") != "1"
        or "CCACHE_DISABLE" in os.environ
        or os.environ.get("NVCC_PREPEND_FLAGS")
        or os.environ.get("NVCC_APPEND_FLAGS")
        or os.environ.get("NVCC_CCBIN")
        or not os.path.isabs(compiler)
        or os.path.basename(compiler) != "nvcc"
    ):
        return False
    return all(
        arg in _RELEASE_OPTIONS
        or arg.startswith(("-I", "-D", "-std=", "-gencode=", "--threads="))
        or os.path.isabs(arg)
        for arg in args
    )


def main(compiler: str, args: list[str]) -> int:
    """Run the supplied compiler with its original arguments on every bypass."""
    settings = os.environ.get("TRTLLM_FLASHINFER_CCACHE_COMMAND")
    if settings and _cacheable(compiler, args):
        # ccache needs the short spelling to recognize NVCC dependency generation.
        flags = ["-MD" if arg == "--generate-dependencies-with-compile" else arg for arg in args]
        command = [
            *shlex.split(settings),
            "namespace=trtllm-flashinfer-release-v3",
            # Look up the host compiler on the same PATH as NVCC.
            "path=",
            "depend_mode=true",
            "hash_dir=false",
            f"compiler={compiler}",
            compiler,
            *flags,
        ]
        try:
            return subprocess.call(command)
        except OSError:
            # The checked executable can disappear between bootstrap and compilation.
            pass
    return subprocess.call([compiler, *args])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
