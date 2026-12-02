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
"""Use a bounded native lock wait for shared TRTLLM-Gen FMHA metadata.

Only HTTP metadata downloads with an expected checksum and no supplied
``lock_timeout`` change: FlashInfer receives 600 seconds for each lock acquisition.
This is not an idle deadline or a guarantee covering the owner's entire transfer
and retry budget. FlashInfer still owns its canonical lock, checksum recheck,
temporary files, publication and cleanup. No progress observer is installed.
Unclassifiable calls retain the native arguments and timeout.
"""

import inspect
import os
from functools import wraps
from pathlib import Path
from typing import Any

_FMHA_METADATA_LOCK_TIMEOUT_S = 600
_INSTALLED_MARKER = "_trtllm_fmha_metadata_lock_timeout"


def install_fmha_metadata_lock_timeout() -> bool:
    """Override only the omitted HTTP metadata wait of a compatible downloader."""
    try:
        from flashinfer.artifacts import ArtifactPath
        from flashinfer.jit import cubin_loader
    except ImportError:
        return False

    original = getattr(cubin_loader, "download_file", None)
    if getattr(original, _INSTALLED_MARKER, False):
        return False
    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        return False
    if not {
        "source",
        "destination",
        "lock_timeout",
        "expected_sha256",
    } <= signature.parameters.keys() or signature.parameters["lock_timeout"].kind not in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return False

    @wraps(original)
    def download_file(*args: Any, **kwargs: Any) -> bool | None:
        try:
            arguments = signature.bind(*args, **kwargs).arguments
        except TypeError:
            return original(*args, **kwargs)
        if "lock_timeout" not in arguments and arguments.get("expected_sha256") is not None:
            source = arguments.get("source")
            destination = arguments.get("destination")
            if not isinstance(source, str) or not isinstance(destination, (str, Path)):
                return original(*args, **kwargs)
            artifact_dir = cubin_loader.FLASHINFER_CUBIN_DIR / ArtifactPath.TRTLLM_GEN_FMHA
            if (
                Path(destination)
                in (
                    artifact_dir / "checksums.txt",
                    artifact_dir / "include" / "flashInferMetaInfo.h",
                )
                and source.lstrip().lower().startswith(("http://", "https://"))
                and not os.path.exists(source)
            ):
                kwargs["lock_timeout"] = _FMHA_METADATA_LOCK_TIMEOUT_S
        return original(*args, **kwargs)

    setattr(download_file, _INSTALLED_MARKER, True)
    cubin_loader.download_file = download_file
    return True
