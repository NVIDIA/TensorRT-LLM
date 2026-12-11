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
"""Whether this process serves a stage of a pipeline-parallel DFlash context server.

Such a server is a disaggregated context server at ``pipeline_parallel_size > 1``
whose speculative config is a one-model DFlash drafter on the TRTLLM attention
backend, and whose decoder is built by a modeling target that serves a pipeline
stage of a context server (the MuseSparkOpen ``pp_dflash_context_server()``
scope). Its last stage writes the DFlash drafter's prompt context into draft KV
layers that share the target's KV cache manager. Two things mark such a server:

* the decoder's construction decides it from that configuration and records it
  (:func:`set_pp_dflash_context_server`);
* ``TRTLLM_PP_DFLASH_CONTEXT=1`` (default off), set on every rank of the server,
  declares it before any model is built.

Every component that changes its behavior for such a server reads it through
:func:`pp_dflash_context_enabled`, so they cannot disagree on its value:

* the KV cache creator places every draft layer on the last stage, and every
  stage charges the drafter's block width;
* the KV cache manager of every stage keeps only the drafter's attention window
  of each prompt's drafter context (plus the reuse rewind and one block), which
  the model engine hands to the drafter context write, and caps reuse claims so
  that no request's window inherits a row that was not written
  (``KVCacheManagerV2.enable_draft_context_window``);
* the MuseSparkOpen decoder admits the drafter on a pipeline stage when its
  modeling target asks for it;
* the cache transceiver publishes the instance-wide draft-layer count.

``TRTLLM_PP_STAGE_KV_BALANCE=1`` (default off), read through
:func:`pp_stage_kv_balance_enabled`, sizes the KV pools of every pipeline
stage of a context server:

* the non-first stages keep their own device quota above the token capacity
  synced over the stages, once they run the first stage's batch
  (``TLLM_PP_ADOPT_LEADER_SCHEDULE=1`` or ``TLLM_PP_STAGE_AGREE=1``), so their
  surplus pages keep reusable blocks on the device;
* together with ``TRTLLM_PP_DFLASH_CONTEXT=1``, every stage sizes the
  sliding-window share of a configured ``pool_ratio`` for the token capacity
  of the stage whose sliding-window target layers take the fewest bytes per
  token, instead of its own, so that no stage holds fewer sliding-window
  tokens than the others because it holds more sliding-window layers.

The two switches it replaces, ``TLLM_PP_FOLLOWER_KEEP_DEVICE_QUOTA`` and
``TRTLLM_PP_STAGE_SWA_BALANCE``, raise when set (``retired_env``).

This module imports nothing from the package at import time, so any of them can
import it.
"""

import os
from typing import Mapping, Optional

PP_DFLASH_CONTEXT_ENV = "TRTLLM_PP_DFLASH_CONTEXT"
PP_STAGE_KV_BALANCE_ENV = "TRTLLM_PP_STAGE_KV_BALANCE"
#: The switches ``PP_STAGE_KV_BALANCE_ENV`` replaces; a set one raises.
PP_STAGE_KV_BALANCE_RETIRED_ENVS = {
    "TLLM_PP_FOLLOWER_KEEP_DEVICE_QUOTA": f"{PP_STAGE_KV_BALANCE_ENV}=1",
    "TRTLLM_PP_STAGE_SWA_BALANCE": f"{PP_STAGE_KV_BALANCE_ENV}=1",
}


_pp_dflash_context_server = False


def set_pp_dflash_context_server(enabled: bool) -> None:
    """Record whether this process serves a stage of a pipeline-parallel DFlash context server.

    Called by the decoder's construction, on every rank of the server alike.
    """
    global _pp_dflash_context_server
    _pp_dflash_context_server = bool(enabled)


def pp_dflash_context_enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether this process serves a pipeline-parallel DFlash context server.

    True when a decoder construction recorded it (:func:`set_pp_dflash_context_server`)
    or when ``TRTLLM_PP_DFLASH_CONTEXT`` is ``"1"`` after stripping whitespace.
    ``environ`` defaults to ``os.environ``; it is read on every call.
    """
    if _pp_dflash_context_server:
        return True
    env = os.environ if environ is None else environ
    return env.get(PP_DFLASH_CONTEXT_ENV, "0").strip() == "1"


def pp_stage_kv_balance_enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether the pipeline stages size their KV pools for each other (module docstring).

    True only when ``TRTLLM_PP_STAGE_KV_BALANCE`` is ``"1"`` after stripping
    whitespace. ``environ`` defaults to ``os.environ``; it is read on every
    call.

    Raises:
        RetiredEnvError: for a set retired switch (``PP_STAGE_KV_BALANCE_RETIRED_ENVS``).
    """
    # Imported here so that the import of this module stays free of the package.
    from tensorrt_llm._torch.retired_env import check_retired_env

    env = os.environ if environ is None else environ
    check_retired_env(PP_STAGE_KV_BALANCE_RETIRED_ENVS, env, context="[pp-stage-kv-balance]")
    return env.get(PP_STAGE_KV_BALANCE_ENV, "0").strip() == "1"
