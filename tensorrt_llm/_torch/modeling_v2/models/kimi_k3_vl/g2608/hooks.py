# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's switch points to the Kimi K3 Helix16 generation target.

``TRTLLM_K3_ULL_GEN=1`` (default off) serves the Kimi K3 vision-language checkpoint on a
disaggregated generation server with the target. Three engine functions read the switch and, when
it is on, take their class from here:

* ``AutoModelForCausalLM._resolve_class``: the target's outer model (:func:`model_class`), which
  builds no vision tower and checks the deployment (``validation``) when it is built;
* ``get_kv_cache_manager_cls`` (NVFP4 KV): ``K3UllCacheManager`` (:func:`kv_cache_manager_class`);
* ``get_spec_metadata`` (standalone DSpark): ``K3UllSpecMetadata`` (:func:`spec_metadata_class`).

The executor reads the switch once, at construction, and then takes the target's executor events
from the model it serves (:func:`executor_events`); the overlap loop calls them. The model engine
does the same for the target's decode prologue (:func:`decode_prologue`), which its input
preprocessing runs first, and for the target's check of its Helix steps for the engine's batched
input commit (:func:`helix_input_commit`).

The engine imports this module only when the switch is on, so with the switch off no module of the
target is loaded.
"""

from typing import Any, Callable, Optional

#: The switch (read by the engine at each switch point, never by this module at import).
ULL_GEN_ENV = "TRTLLM_K3_ULL_GEN"
#: The checkpoint architecture the target serves.
ARCHITECTURE = "KimiK3ForConditionalGeneration"


def model_class(architecture: str) -> type:
    """The target's outer model for :data:`ARCHITECTURE`.

    Raises for any other architecture: the switch serves only that checkpoint, and the other two
    switch points would otherwise hand the target's classes to another model.
    """
    if architecture != ARCHITECTURE:
        raise ValueError(
            f"{ULL_GEN_ENV}=1 selects the Kimi K3 Helix16 generation target, which serves the "
            f"{ARCHITECTURE} checkpoint, not {architecture}"
        )
    from ..kimi_k3_nvfp4__sm_107__helix16_moetp16ep1.modeling import (
        ModelingV2KimiK3Nvfp4Sm107Helix16Moetp16ep1,
    )

    return ModelingV2KimiK3Nvfp4Sm107Helix16Moetp16ep1


def kv_cache_manager_class() -> type:
    """The target's KV cache manager: KDA checkpoints and the drafter's private context layers."""
    from ..ops.cache.k3_ull_cache_manager import K3UllCacheManager

    return K3UllCacheManager


def spec_metadata_class() -> type:
    """The target's speculative metadata: its DSpark worker's slot contract and Philox windows."""
    from .spec import K3UllSpecMetadata

    return K3UllSpecMetadata


def executor_events(model: object) -> object:
    """The executor events the target declares (its ``runtime_hooks.executor_events``).

    ``model`` is the model the executor serves, which is the target's outer model while the switch
    is on. The executor calls ``before_overlap_loop()`` on its own thread when the overlap loop
    starts and ``on_iteration(iteration)`` before it schedules each iteration (see
    ``ops/common/k3_ull_runtime.StepShellEvents``). Raises when the model declares no events: the
    switch serves only the target.
    """
    return _declared(model, "executor_events", "executor events")


def decode_prologue(model: object, engine: object) -> Callable[[dict], bool]:
    """The decode prologue the target declares (its ``runtime_hooks.decode_prologue``), bound to
    the model engine ``engine`` that serves ``model``.

    The engine calls the returned ``run(inputs)`` first in its input preprocessing. The prologue
    either writes the step's head (the overlap scheduler's position and KV length corrections and
    the Helix verify-group buffers) with one kernel and returns True, or returns False before any
    device work for a step it does not cover, which then runs the engine's own statements. It reads
    the engine through :class:`.runtime.DecoderInputPreparer`, and ``enable_spec_decode`` and
    ``runtime_draft_len`` when it runs. Raises when the model declares no prologue: the switch serves
    only the target.
    """
    prologue = _declared(model, "decode_prologue", "a decode prologue")
    from .runtime import DecoderInputPreparer

    preparer = DecoderInputPreparer(engine)

    def run(inputs: dict) -> bool:
        return prologue(
            preparer,
            inputs,
            enable_spec_decode=engine.enable_spec_decode,
            runtime_draft_len=engine.runtime_draft_len,
        )

    return run


def helix_input_commit(model: object) -> Callable[..., Optional[str]]:
    """The target's check of a Helix step for the engine's batched input commit.

    The engine's batched input commit (``pyexecutor/input_commit.py``, ``TRTLLM_GEN_HOST_BUNDLE=1``)
    skips every Helix step ("helix"): the input preparation it audited for staged buffers that a
    device operation reads before the commit does not include Helix. The target declares a packed
    step-input upload (``runtime_hooks.pack_step_inputs``), one input commit per decode step, and on
    its steps no device operation between ``InputCommit.begin`` and ``commit`` reads a staged
    buffer:

    * the Helix input preparation is host-only and stages its two buffers
      (``TrtllmAttentionMetadata.update_helix_param``); the overlap scheduler's corrections and the
      verify-group buffers derived from the positions run in the forward, after the commit;
    * the FP4 MLA metadata of a CUDA-graph step is host-only (``configure_fp4_mla_device_page_table``;
      ``_prepare_fp4_mla_append_metadata`` leaves the append metadata to the replay), so the FP4 MLA
      pools need no skip ("high_precision_kv") either;
    * the target's speculative metadata stages its uploads, and its drafter slot writes touch no
      staged buffer (``spec.K3UllSpecMetadata.prepare``); its Mamba metadata stages the aligned state
      indices when the base staged its own (``K3UllMambaMetadata``).

    Returns ``skip_reason(scheduled_requests, kv_cache_manager, attn_metadata)``, the engine's checks
    that follow its Helix one (``PyTorchModelEngine._input_commit_skip_reason``) without the FP4 MLA
    pool one: the reason the step cannot use the commit, or None. Raises when the model declares no
    packed step-input upload: the switch serves only the target.
    """
    _declared(model, "pack_step_inputs", "a packed step-input upload")
    from tensorrt_llm._torch.attention_backend.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.pyexecutor.model_engine import _ugpu_forkjoin_enabled

    def skip_reason(scheduled_requests, kv_cache_manager, attn_metadata) -> Optional[str]:
        if type(attn_metadata) is not TrtllmAttentionMetadata:
            return "attn_backend"
        if attn_metadata.enable_flash_mla:
            return "flash_mla"
        if _ugpu_forkjoin_enabled(kv_cache_manager):
            return "ugpu_forkjoin"
        if any(request.is_dummy for request in scheduled_requests.generation_requests):
            return "dummy_requests"
        return None

    return skip_reason


def _declared(model: object, field: str, what: str) -> Any:
    """``model.runtime_hooks.<field>``; raises when the model declares no hooks or not this one."""
    hooks = getattr(type(model), "runtime_hooks", None)
    value = getattr(model.runtime_hooks, field) if hooks is not None else None
    if value is None or value is False:
        raise ValueError(
            f"{ULL_GEN_ENV}=1 serves the Kimi K3 Helix16 generation target, whose model declares "
            f"{what}; {type(model).__name__} declares none"
        )
    return value


__all__ = [
    "ARCHITECTURE",
    "ULL_GEN_ENV",
    "decode_prologue",
    "executor_events",
    "helix_input_commit",
    "kv_cache_manager_class",
    "model_class",
    "spec_metadata_class",
]
