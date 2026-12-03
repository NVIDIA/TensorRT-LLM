# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the one answer to "is the switch on".

The feature is turned on by ``kv_cache_config.level_mix`` (``llm_args.KvLevelMixConfig``). The process-wide switch
every hook of the manager, the executor, the codec and the readers asks is still the variable
``TRTLLM_KV_LEVEL_MIX``: ``apply_level_mix_config`` exports the configuration into it (in the process that builds
the executor, before anything reads it) unless the user set the variable, which then overrides the configuration
for experiments. Unset, empty, ``0`` or ``off`` (any case, spaces ignored) means off; anything else means on and
is parsed by ``level_mix_wiring.read_level_mix_switch``. A value that means "off" never enters a level-mix branch.

This module imports nothing of the package at load time: the manager and the executor import it at load time,
with the switch off as well. (``apply_level_mix_config`` imports ``level_mix_method`` when it is given a level
method, or a ``level_mix`` that holds shares only.)
"""

import os
from typing import Optional

#: The switch. Off by default.
LEVEL_MIX_ENV = "TRTLLM_KV_LEVEL_MIX"
#: Spellings of "off" (after strip() and lower()), for the switch and for every on/off variable next to it.
OFF_VALUES = frozenset(("", "0", "off"))


def env_flag(name: str) -> bool:
    """Whether the environment variable ``name`` is set to something other than a spelling of "off"."""
    return os.environ.get(name, "").strip().lower() not in OFF_VALUES


def level_mix_enabled() -> bool:
    """Whether ``TRTLLM_KV_LEVEL_MIX`` asks for level-mix (off by default)."""
    return env_flag(LEVEL_MIX_ENV)


def level_mix_setting() -> str:
    """The switch's value without surrounding spaces; empty when it is off."""
    return os.environ[LEVEL_MIX_ENV].strip() if level_mix_enabled() else ""


#: The value this process exported from a configuration, while the variable still holds it; None otherwise.
_exported: Optional[str] = None
#: ``(value written, the user's value before)`` while the variable the USER set holds the narrower setting a
#: model family runs with; None otherwise. The next executor gets the user's value back.
_narrowed: Optional[tuple] = None
#: ``(spelling a configuration asked for, spelling that runs)`` of the last time a value exported from a
#: configuration was narrowed (``export_effective_setting``); None otherwise. A manager that keeps one GPU level
#: whatever is asked (a separate draft manager) exports its configuration like every manager and puts the
#: decided spelling back with it (``restore_effective_setting``).
_decided: Optional[tuple] = None
#: What the executor knows about its deployment (``level_mix.LevelMixFacts``); None without an executor.
_deployment_facts: Optional[object] = None
#: Keys of the start-up messages already logged for this executor (``first_time``).
_announced: set = set()


def config_switch_setting(level_mix_config: object) -> str:
    """The switch value that stands for a ``kv_cache_config.level_mix``; empty when it builds no low level.

    The value tells the modules that only read the variable what kind of levels exist: ``cold_page_host`` (no low
    GPU level), ``cold_page`` (a low GPU level filled by memory pressure), ``first_last_n:<N>:<N>`` (a low GPU
    level filled by a policy; N = what the policy keeps in level 0).
    """
    mode = getattr(level_mix_config, "mode", None)
    if mode in (None, "offload"):
        return ""
    if mode == "cold_page":
        return "cold_page_host"
    if mode == "no_requant_cold_page":
        return "cold_page"
    policy = getattr(level_mix_config, "policy", None)
    first_n = getattr(policy, "first_n", getattr(policy, "protect_first_n", 256))
    last_n = getattr(policy, "last_n", getattr(policy, "protect_last_n", 256))
    return f"first_last_n:{int(first_n)}:{int(last_n)}"


def apply_level_mix_config(kv_cache_config: object, *, reset: bool = False, method: Optional[object] = None) -> None:
    """Export ``kv_cache_config.level_mix`` into the process-wide switch, unless the user set the variable.

    Called by the executor before it builds anything of the KV cache (``reset=True``: the configuration of a new
    executor replaces what an earlier one exported, so one without ``level_mix`` runs with the switch off), and
    by every manager for its own configuration (export only: a manager never takes the switch away from the
    others of its executor; one whose configuration has no ``level_mix`` simply gets no levels).

    ``method``: the level method the configuration names in ``kv_cache_compression_config`` (the object main's
    factory built). Its level layout is derived from ``kv_cache_config.level_mix`` and the method's class
    (``level_mix_method.requested_level_mix``); the configuration object is only read.
    """
    global _exported, _narrowed, _deployment_facts, _decided
    current = os.environ.get(LEVEL_MIX_ENV)
    if reset:
        # A new executor: what the last one knew about its deployment and what it narrowed are gone.
        _deployment_facts = None
        _decided = None
        _announced.clear()
        if _narrowed is not None:
            written, before = _narrowed
            if current == written:
                os.environ[LEVEL_MIX_ENV] = before
                current = before
            _narrowed = None
    if reset and _exported is not None:
        if current == _exported:
            del os.environ[LEVEL_MIX_ENV]
            current = None
        _exported = None
    if current is not None:
        return  # the user's variable overrides the configuration (also when it says "off"), or already exported
    level_mix_config = getattr(kv_cache_config, "level_mix", None)
    if method is not None or (level_mix_config is not None and getattr(level_mix_config, "mode", "") is None):
        # A level method, or shares without a method (refused there): the layout is derived, never written.
        from .level_mix_method import requested_level_mix

        level_mix_config = requested_level_mix(kv_cache_config, method)
    setting = config_switch_setting(level_mix_config) if level_mix_config is not None else ""
    if setting:
        os.environ[LEVEL_MIX_ENV] = setting
        _exported = setting


def release_exported_switch() -> None:
    """Take back what this process wrote into the variable: the last manager with a hook delivery (a manager
    that ran the cache levels, or one a level policy was bound to) was shut down.

    The variable is then what it was before a configuration was exported into it: removed when the process
    exported it (``apply_level_mix_config``, ``export_effective_setting``), and the user's own value again
    where a model family's narrower setting had replaced it. So nothing of a level method stays in the process
    environment after its managers: a later executor of this process with nothing configured is main, and a
    process started afterwards inherits no switch. (While such a manager lives the variable is set; a later
    executor exports its own configuration again, and a manager exports its own when it is built.)
    """
    global _exported, _narrowed
    current = os.environ.get(LEVEL_MIX_ENV)
    if _narrowed is not None:
        written, before = _narrowed
        if current == written:
            os.environ[LEVEL_MIX_ENV] = before
            current = before
        _narrowed = None
    if _exported is not None:
        if current == _exported:
            del os.environ[LEVEL_MIX_ENV]
        _exported = None


def switch_is_from_config() -> bool:
    """Whether the switch value in the environment was exported from a configuration by this process."""
    return _exported is not None and os.environ.get(LEVEL_MIX_ENV) == _exported


def low_gpu_level_requested() -> bool:
    """Whether the switch asks for a low-precision GPU level that attention reads in place.

    True for every setting but ``cold_page_host`` (one GPU level). The value in the variable is the mode that
    runs for the model family (``export_effective_setting``), so this is also "a low GPU level is built".
    """
    return level_mix_enabled() and level_mix_setting().lower() != "cold_page_host"


def policy_moves_blocks() -> bool:
    """Whether the mode that runs moves blocks to the low GPU level by a policy (the spellings ``1`` / ``on`` /
    ``true`` / ``first_last_n:<N>:<N>`` of the switch; the cold-page settings move by memory pressure only)."""
    setting = level_mix_setting().lower()
    return setting in ("1", "on", "true") or setting.startswith("first_last_n")


def export_effective_setting(setting: str) -> None:
    """Put the mode that really runs into the process-wide switch (``setting`` empty: level-mix is off).

    A model family that cannot run the mode the user asked for runs a narrower one
    (``level_mix.effective_settings``). The modules that read only the variable must see that one: several of
    them take "a low GPU level exists" from its spelling. A value exported from a configuration is replaced; a
    value the user set is replaced too (by ``off`` when nothing of level-mix runs) and restored for the next
    executor.
    """
    global _exported, _narrowed, _decided
    current = os.environ.get(LEVEL_MIX_ENV)
    if (current or "").strip() == setting:
        return
    if _exported is not None and current == _exported:
        _decided = (current, setting)
        if setting:
            os.environ[LEVEL_MIX_ENV] = setting
            _exported = setting
        else:
            del os.environ[LEVEL_MIX_ENV]
            _exported = None
        return
    if current is None:
        if setting:
            os.environ[LEVEL_MIX_ENV] = setting
            _exported = setting
        return
    # The user's variable.
    if not setting and not level_mix_enabled():
        return  # already a spelling of "off"
    written = setting or "off"
    if _narrowed is None or _narrowed[0] != current:
        _narrowed = (written, current)
    else:
        _narrowed = (written, _narrowed[1])
    os.environ[LEVEL_MIX_ENV] = written


def keep_requested_setting() -> None:
    """The mode a manager runs is the one that was asked for: forget an earlier narrowing of the same
    configuration (another manager class of this process ran it narrower)."""
    global _decided
    _decided = None


def restore_effective_setting() -> None:
    """Put the decided spelling back after a manager exported its configuration again.

    A mode narrowed to "off" removes the variable, so the next manager's ``apply_level_mix_config`` exports the
    requested spelling once more. A manager that then decides its own mode narrows it again; a manager that
    keeps one GPU level without deciding anything (a separate draft manager) calls this instead, so that the
    read-path modules do not see a low GPU level that the target manager does not have.
    """
    if _decided is not None and _exported is not None and os.environ.get(LEVEL_MIX_ENV) == _exported == _decided[0]:
        export_effective_setting(_decided[1])


def set_deployment_facts(facts: Optional[object]) -> None:
    """Remember what the executor knows about its deployment for the managers it builds."""
    global _deployment_facts
    _deployment_facts = facts


def deployment_facts() -> Optional[object]:
    """What the executor of this process left for its managers; None for a manager built without one."""
    return _deployment_facts


def first_time(key: str) -> bool:
    """Whether a start-up message with this key was not logged yet for the current executor."""
    if key in _announced:
        return False
    _announced.add(key)
    return True
