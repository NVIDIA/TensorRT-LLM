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
"""The level layout of KV cache manager v2.

Users configure levels only through main's entries (the mixed-precision KV dtype, cold-page compression) and the
shares in ``kv_cache_config.cache_levels``. :class:`LevelLayout` is the layout the manager derives from them (and that
tests build directly); :class:`FirstLastNLevelConfig` is the configuration the mixed-precision dtype runs as.
"""

from typing import Annotated, ClassVar, Literal, Optional, Tuple, Union

from pydantic import NonNegativeInt, model_validator
from typing_extensions import TypeAlias

from tensorrt_llm.llmapi.llm_args import Field, KvCacheCompressionConfig, KvCacheLevelsConfig
from tensorrt_llm.llmapi.utils import StrictBaseModel


class LevelPolicyConfig(StrictBaseModel):
    """Base of the level policies of ``kv_cache_config.cache_levels``: which blocks of a running
    request sit in which cache level. A policy never changes the physical KV length."""

    changes_physical_kv_length: ClassVar[bool] = False

    name: str = Field(
        status="prototype", description="Name of the level policy; selects the policy class."
    )


class NoLevelPolicyConfig(LevelPolicyConfig):
    """No policy: blocks change level only under memory pressure."""

    name: Literal["none"] = Field(
        default="none", status="prototype", description="No policy object is created."
    )


class FirstLastNLevelPolicyConfig(LevelPolicyConfig):
    """Keep the first N and the last N tokens of every sequence in the high-precision GPU level."""

    name: Literal["first_last_n"] = Field(
        default="first_last_n", status="prototype", description="The first-N / last-N level policy."
    )
    first_n: NonNegativeInt = Field(
        default=256,
        status="prototype",
        description="Leading tokens of every sequence that stay in the high-precision GPU level, "
        "rounded up to whole cache blocks.",
    )
    last_n: NonNegativeInt = Field(
        default=256,
        status="prototype",
        description="Most recent committed tokens of every sequence that stay in the high-precision "
        "GPU level, widened to whole cache blocks. The tail that speculative decoding may "
        "rewind is kept on top of it.",
    )


LevelPolicyConfigType: TypeAlias = Annotated[
    Union[NoLevelPolicyConfig, FirstLastNLevelPolicyConfig],
    Field(discriminator="name"),
]


class LevelLayout(KvCacheLevelsConfig):
    """The level layout a KV cache manager runs on: the shares, and the mode the configured feature derives
    (``first_last_n`` for the mixed-precision dtype, ``cold_page`` / ``no_requant_cold_page`` for cold-page
    compression)."""

    mode: Optional[
        Literal["offload", "cold_page", "no_requant_cold_page", "first_last_n", "policy"]
    ] = Field(
        default=None,
        status="prototype",
        description="None (default): the block gives the shares of the cache levels of the level "
        "method named in `kv_cache_compression_config`. A mode is the engineering "
        "spelling of a layout: `offload`: high precision everywhere (today's host / "
        "disk offload). `cold_page`: host and disk hold low-precision pages, decoded "
        "when they return to the GPU. `no_requant_cold_page`: a low-precision GPU "
        "level below the high one; under pressure pages are converted once on the "
        "GPU, copied to host / disk and back, and read in the low GPU level. "
        "`first_last_n`: the first-N / last-N policy moves the middle of every "
        "sequence to the low GPU level. `policy`: the level method the manager is "
        "handed moves blocks along the cells it defines.",
    )
    low_format: str = Field(
        default="auto",
        status="prototype",
        description="Name of the low-precision page format. `auto` takes the model's own: the "
        "record format attention can read on the GPU.",
    )
    policy: Optional[LevelPolicyConfigType] = Field(
        default=None,
        status="prototype",
        description="With `mode` only: the level policy of the layout. None takes the mode's: none "
        "for the cold-page modes and `offload`, first_last_n(256, 256) for "
        "`first_last_n`; `policy` requires one.",
    )

    @model_validator(mode="after")
    def validate_mode(self) -> "LevelLayout":
        if self.mode is None:
            # The shares of a level method (kv_cache_compression_config names it): they
            # are checked against the method's layout where the managers are built.
            if self.policy is not None:
                raise ValueError(
                    "kv_cache_config.cache_levels.policy is set without cache_levels.mode. The "
                    "level method and its parameters are named in "
                    "kv_cache_compression_config; cache_levels holds the shares of the levels."
                )
            return self
        # The mode table and its rules live with the level plan; importing it loads no
        # GPU code (standard library only).
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import (
            resolve_settings,
            settings_from_config,
        )

        resolve_settings(settings_from_config(self))
        return self


def as_layout(cache_levels: object) -> Optional[LevelLayout]:
    """``cache_levels`` (None, a dict, the user's shares or a layout) as a :class:`LevelLayout`."""
    if cache_levels is None or isinstance(cache_levels, LevelLayout):
        return cache_levels
    if isinstance(cache_levels, dict):
        return LevelLayout(**cache_levels)
    return LevelLayout(**cache_levels.model_dump())


class KvLevelMethodConfig(KvCacheCompressionConfig):
    """Base of the level methods of KV cache manager v2: algorithms that decide which
    blocks sit in which cache level (a cache level is one hardware at one precision).

    A level method is a KV-cache compression algorithm whose manager class is a
    ``KvLevelPolicy`` (``pyexecutor/kv_cache/levels/methods/level_method.py`` is the
    author's guide). Its config class is not a field of the user's configuration: main's
    entries build it (``levels/methods/entries.py``; the mixed-precision KV dtype runs as
    ``FirstLastNLevelConfig``). It never changes the physical KV length, and it moves
    committed blocks only, so block reuse and speculative decoding keep working.

    ``kv_cache_config.cache_levels`` may give the shares of the cache levels
    (``gpu_lo_fraction``, ``host_lo_fraction``, ``disk_lo_fraction``) and may be left out:
    the method then takes its own default shares. Which levels are built and which cells of
    the transition matrix exist belong to the method's class. No configuration object is
    changed: the level layout is derived where the KV cache managers are built
    (``level_layout``).
    """

    is_level_method: ClassVar[bool] = True
    """What the executor and the KV cache manager recognise a level method by."""

    cache_levels_mode: ClassVar[str] = "policy"
    """Today's spelling of the layout of a method that builds a low-precision GPU level
    (``kv_cache_config.cache_levels.mode`` as the cache-levels code reads it)."""

    low_levels: ClassVar[Optional[Tuple[str, ...]]] = None
    """The low-precision levels the method's class declares, when the config class states
    them as well: a ``cache_levels`` that contradicts the method is then refused when the
    arguments are validated, before the model is loaded. None (the default): only the
    method's class says it, and it is asked where the KV cache managers are built."""

    def supports_block_reuse(self) -> bool:
        return True

    def supports_speculative_decoding(self) -> bool:
        return True

    @property
    def name(self) -> str:
        """The algorithm's name, as the cache-levels state and trace call a policy."""
        return self.algorithm

    def cache_levels_policy(self) -> "LevelPolicyConfig":
        """Today's spelling of this method inside ``kv_cache_config.cache_levels.policy``.

        The cache-levels code reads a layout as ``cache_levels.mode`` / ``policy``; ``level_layout``
        gives it this spelling. ``none``: the cache-levels runtime creates no policy object of
        its own (the method object main's factory built is handed to the manager), and the
        cells of the transition matrix come from the declarations of the method's class.
        """
        return NoLevelPolicyConfig()

    def level_layout(
        self,
        cache_levels: Optional["KvCacheLevelsConfig"],
        *,
        low_levels: Optional[Tuple[str, ...]] = None,
    ) -> Optional["KvCacheLevelsConfig"]:
        """The level layout this method runs on, derived from what the user wrote in
        ``kv_cache_config.cache_levels``, in the spelling the cache-levels code reads (``mode``
        and ``policy``). NOTHING IS WRITTEN: the user's objects stay as they are and the
        result is used where the KV cache managers are built.

        - no ``cache_levels``: the method's own layout with its own default shares; None
          (main's cache tiers) for a method that declares no low-precision level;
        - ``cache_levels`` with shares only (no ``mode``): the same layout with the user's
          shares, which are pinned;
        - ``cache_levels`` with ``mode`` (and ``policy``): the engineering spelling. It must
          agree with the method.

        Args:
            cache_levels: ``kv_cache_config.cache_levels`` as the user wrote it.
            low_levels: The low-precision levels the method's CLASS declares (its
                ``requires_levels`` and the levels its cells name). None: the config
                class's own ``low_levels``; when that is None too they are not known yet
                (argument validation, before the class is imported): only what the two
                configurations say about each other is checked, and what the user wrote
                is returned.

        Raises:
            ValueError: ``cache_levels`` names another mode or another policy than the method,
                or gives a share to a method that builds no low-precision level. The
                message names both sides.
        """
        algorithm = self.algorithm
        own_mode = self.cache_levels_mode
        policy = self.cache_levels_policy()
        if low_levels is None:
            low_levels = type(self).low_levels
        known = low_levels is not None
        low = tuple(str(level) for level in (low_levels or ()))
        needs_gpu_lo = "gpu.lo" in low
        if (
            known
            and low
            and not needs_gpu_lo
            and (cache_levels is None or getattr(cache_levels, "mode", None) is None)
        ):
            raise ValueError(
                f"kv_cache_compression_config.algorithm={algorithm!r} declares the "
                f"low-precision level(s) {list(low)} without gpu.lo; such a layout is not "
                "derived from the method in this version. Write it in "
                "kv_cache_config.cache_levels.mode (for example cold_page)."
            )
        if cache_levels is None:
            if not known or not needs_gpu_lo:
                return None
            return LevelLayout(mode=own_mode, policy=policy)

        def derived(mode: str) -> "KvCacheLevelsConfig":
            # A new object: validated again (the shares against the layout), never the user's.
            fields = cache_levels.model_dump(exclude={"mode", "policy"})
            try:
                return LevelLayout(**fields, mode=mode, policy=policy)
            except ValueError as error:
                raise ValueError(
                    f"kv_cache_config.cache_levels does not fit the level method "
                    f"kv_cache_compression_config.algorithm={algorithm!r} (its layout is "
                    f"cache_levels.mode={mode!r}): {error}"
                ) from None

        if getattr(cache_levels, "mode", None) is None:
            if not known:
                return cache_levels
            if not needs_gpu_lo:
                given = {
                    name: getattr(cache_levels, name)
                    for name in ("gpu_lo_fraction", "host_lo_fraction", "disk_lo_fraction")
                    if getattr(cache_levels, name)
                }
                if given:
                    raise ValueError(
                        f"kv_cache_config.cache_levels gives {given}, but the level method "
                        f"kv_cache_compression_config.algorithm={algorithm!r} builds no "
                        "low-precision level (its class declares none): there is no level "
                        "these shares apply to. Remove them."
                    )
                return None
            return derived(own_mode)
        # The engineering spelling: the method is written in cache_levels as well.
        mode = getattr(cache_levels, "mode", None)
        if not known:
            allowed = {own_mode, "policy", "offload", "cold_page", "no_requant_cold_page"}
        elif needs_gpu_lo:
            allowed = {own_mode, "policy"}
        else:
            # A layout no method has to fill: the method runs on it as it is.
            allowed = {"offload", "cold_page", "no_requant_cold_page"}
        if mode not in allowed:
            runs_on = (
                "a layout of its own with a low-precision GPU level"
                if needs_gpu_lo or not known
                else "the levels as they are (it declares no low-precision level)"
            )
            raise ValueError(
                f"kv_cache_compression_config.algorithm={algorithm!r} and "
                f"kv_cache_config.cache_levels.mode={mode!r} disagree: the method runs on "
                f"{runs_on}, which cache_levels spells mode in {sorted(allowed)}. Remove "
                "cache_levels.mode: cache_levels holds the shares of the levels, the method is "
                "named in kv_cache_compression_config."
            )
        written = getattr(cache_levels, "policy", None)
        if written is not None and written.name != "none" and written != policy:
            raise ValueError(
                f"kv_cache_compression_config={self.model_dump()} and "
                f"kv_cache_config.cache_levels.policy={written.model_dump()} disagree. Remove "
                "cache_levels.policy: the method and its parameters are named in "
                "kv_cache_compression_config."
            )
        if mode in ("offload", "cold_page", "no_requant_cold_page"):
            return cache_levels
        return derived(mode)


class FirstLastNLevelConfig(KvLevelMethodConfig):
    """Mixed precision by level: the first N and the last N tokens of every sequence stay
    in the high-precision GPU level, the blocks between them move to the low-precision GPU
    level, where attention reads them in place. A token is stored once."""

    cache_levels_mode: ClassVar[str] = "first_last_n"
    low_levels: ClassVar[Optional[Tuple[str, ...]]] = ("gpu.lo",)

    algorithm: Literal["first_last_n"] = Field(default="first_last_n")
    first_n: NonNegativeInt = Field(
        default=256,
        status="prototype",
        description="Leading tokens of every sequence that stay in the high-precision GPU level, "
        "rounded up to whole cache blocks.",
    )
    last_n: NonNegativeInt = Field(
        default=256,
        status="prototype",
        description="Most recent committed tokens of every sequence that stay in the high-precision "
        "GPU level, widened to whole cache blocks. The tail that speculative decoding may "
        "rewind is kept on top of it.",
    )

    def cache_levels_policy(self) -> "LevelPolicyConfig":
        return FirstLastNLevelPolicyConfig(first_n=self.first_n, last_n=self.last_n)
