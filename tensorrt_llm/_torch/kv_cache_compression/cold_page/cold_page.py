# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cold-page method of the cache levels of KV cache manager v2, with its first N / last N window.

Cold page offloading as a level method: the GPU holds high precision only (``gpu.hi``). What leaves it under
memory pressure is quantized into the low-precision level of the host (``host.lo``; with a disk on into
``disk.lo``), and decoded when a request needs it back. That method has no decision to make, so it needs no
object: ``kv_cache_config.level_mix: {mode: cold_page}`` builds its levels and its two cells.

THE OPTION, configured exactly as on main (``llm_args.ColdPageQuantizationCompressionConfig``)::

    kv_cache_compression_config:
      algorithm: quantization_for_cold_page
      mixed_precision_first_n: 256      # the first N tokens of a sequence ...
      mixed_precision_last_n: 256       # ... and its most recent N stay UNQUANTIZED in the cold tiers
    kv_cache_config:
      level_mix: {mode: cold_page}      # the levels are on: the window runs through the level path

Main's promise for the two fields: whole cache pages; full-attention layers; sliding-window layers are
ordinary cold pages. Main keeps a second copy of the window in extra layers of their own life cycle (the
two-pool machinery of the mixed dtype). Here a block is in exactly one level:

==============  ==========  ===========================  ===========================  ==========  ==========
from \\ to       gpu.hi      host.hi                      host.lo                      disk.hi     disk.lo
==============  ==========  ===========================  ===========================  ==========  ==========
gpu.hi          .           T pack (a kept block)        P enc (every other block)    -           -
host.hi         R unpack    .                            -                            P copy      -
host.lo         R dec       -                            .                            -           P copy
disk.hi         R unpack    A copy (prefetch)            -                            .           -
disk.lo         R dec       -                            A copy (prefetch)            -           .
==============  ==========  ===========================  ===========================  ==========  ==========

``P`` memory pressure, ``T`` memory pressure for a page that carries that level as its own pressure target,
``R`` a request's return, ``A`` an algorithm / main's prefetch. The cells this method defines: gpu.hi -> host.lo
(pressure, quantize: THE pressure cell of gpu.hi, because it is a cold-page method: what is not kept is
quantized), host.lo / disk.lo -> gpu.hi (return, decode: there is no low GPU level to read in), and gpu.hi ->
host.hi as the cell of the marked pages (the base default's own cell of that pair, a plain pack). Everything
else is the base default.

Memory pressure makes NO precision decision: between two steps this class writes "your pressure target is
host.hi" on the pages of the kept blocks (``LevelApi.set_pressure_target``), and the pressure path only follows
what is written on a page. Which blocks are kept is main's rule (the native sliding-window rule of main's high
layers, ``AttnLifeCycle::getStaleRange``): with ``H`` tokens of history and blocks of ``B`` tokens, block ``b``
is kept when ``b < ceil(first_n / B)`` or ``b >= (H - last_n) // B``. ``H`` is counted without the tail
speculative decoding may still take back (``LevelApi.rewind_tail_tokens``), so the kept tail is never shorter
than main's. A block that slides out of the tail loses its mark; the marks sit on the pages, so a later request
that reuses the prompt finds the kept head still marked.

One more window is kept, as on main: the one that ends where the request's blocks were last COMMITTED, while
the commits lag the history by a block or more (a manager that commits a prompt at its snapshot points, as the
recurrent-state managers do; a reuse policy that commits the prompt only). A later request resumes at that
point, and main then brings back the first N and the last N BEFORE THAT POINT in high precision (the pages its
high layers had when the blocks were committed), not the last N of what the first request generated afterwards.

Without the window (both fields 0) nothing of this class is built: the cold-page method is today's.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..level_policy.base import KvLevelPolicy
from ..level_policy.level_api import GPU_HI, GPU_LO, RequestRef, request_id_of

if TYPE_CHECKING:
    from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

HOST_HI = "host.hi"
HOST_LO = "host.lo"
DISK_HI = "disk.hi"
DISK_LO = "disk.lo"

#: The cell kind of ``transition_overrides`` for "memory pressure, for a page that carries the destination as
#: its own pressure target" (``level_mix_matrix.TransitionKind.PAGE_PRESSURE``).
PAGE_PRESSURE = "page_pressure"
#: The layer groups whose pages take the mark: attention with full history (main: "applies to full-attention
#: layers; sliding-window layers are stored as ordinary cold pages").
MARKED_KIND = "full history"
#: The algorithm of main's config class this method is an option of.
ALGORITHM = "quantization_for_cold_page"
#: Bytes of a low-precision page per byte of the high-precision page of the same block, for the default shares
#: (a round number below every built format: 352 / 576 for GLM-5.2's records, 288 / 512 for DeepSeek-V4's, 324 /
#: 576 for main's NVFP4 page; it leaves the high level a little more room than the formats need).
LOW_PAGE_PER_HIGH_PAGE = 0.5
#: The least and the most of a hardware's bytes the method gives its high-precision level by default.
MIN_HIGH_SHARE, MAX_HIGH_SHARE = 1.0 / 64, 0.9
WINDOW_FIELDS = ("mixed_precision_first_n", "mixed_precision_last_n")
#: The layout option of main's configuration (the cold page without re-quantization): not an option of the codec.
KEEP_ON_GPU_FIELD = "keep_quantized_on_gpu"


# ---- main's configuration: which part of it is this method's ---------------------------------------------------


def window_of(config: Optional[object]) -> Optional[Tuple[int, int]]:
    """``(first_n, last_n)`` of main's cold-page configuration; None for another algorithm, a level method, or
    a configuration without the window (both fields 0)."""
    if config is None or getattr(config, "algorithm", None) != ALGORITHM:
        return None
    window = getattr(config, "mixed_precision_high_window", None)
    return None if window is None else (int(window[0]), int(window[1]))


def takes_window(config: Optional[object], effective: Optional[object]) -> bool:
    """Whether the level path runs the window of ``config``.

    THE CONDITION: main's cold-page configuration asks for the window AND the levels that run for this model
    family are the cold-page layout of the level framework (``kv_cache_config.level_mix: {mode: cold_page}``,
    or the variable's spelling of it; ``effective`` is the ``level_mix.EffectiveLevelMix`` the executor
    decided). Without a level configuration ``effective`` is None, so a user of main who configured no levels
    gets main's own window (the high layers of the two-pool machinery), unchanged.
    """
    return window_of(config) is not None and getattr(effective, "mode", None) == "cold_page"


def codec_options(config: Optional[object], effective: Optional[object]) -> Optional[object]:
    """The compression configuration the CODEC of the low-precision levels is built from.

    On the level path the window belongs to the method, not to the codec: the codec provider is built from
    the same options without the two window fields, so nothing below it builds main's high layers
    (``KVCacheManagerV2._init_mixed_precision`` reads the window off the provider). Any other configuration
    is returned as it is.
    """
    if not takes_window(config, effective):
        return config
    return config.model_copy(update={name: 0 for name in WINDOW_FIELDS})


def codec_options_at_default(config: Optional[object]) -> bool:
    """Whether ``config`` is main's cold-page configuration with every option of main's NVFP4 codec at its
    default (whatever the two window fields say)."""
    if config is None or getattr(config, "algorithm", None) != ALGORITHM or not hasattr(config, "model_dump"):
        return False  # (an object that is not main's configuration class says nothing about its options)
    exclude = {"algorithm", KEEP_ON_GPU_FIELD, *WINDOW_FIELDS}
    return config.model_dump(exclude=exclude) == type(config)().model_dump(exclude=exclude)


def window_only(config: Optional[object]) -> bool:
    """Whether main's cold-page configuration sets nothing but the window (every option of main's NVFP4 codec
    has its default). Such a configuration can run on a model family whose low-precision levels are written by
    another codec (the record codecs of GLM-5.2 and DeepSeek-V4): it only gives the cold-page method its
    option."""
    return window_of(config) is not None and codec_options_at_default(config)


def names_the_plain_cold_page(config: Optional[object], effective: Optional[object]) -> bool:
    """Whether main's cold-page configuration, on the cold-page layout of the levels, asks for nothing but the
    plain cold page: both window fields 0 and every option of main's NVFP4 codec at its default. On a model
    family whose low-precision levels are written by another codec it is then exactly ``kv_cache_config.
    level_mix: {mode: cold_page}`` (the family's codec, no method object), not a conflict."""
    return (
        window_of(config) is None
        and codec_options_at_default(config)
        and getattr(effective, "mode", None)
        == ("no_requant_cold_page" if getattr(config, KEEP_ON_GPU_FIELD, False) else "cold_page")
    )


def create_cold_page_method(
    config: Optional[object],
    effective: Optional[object],
    codec_provider: Optional[object],
    *,
    model_engine: Optional[object] = None,
    kv_cache_config: Optional[object] = None,
    always: bool = False,
) -> Optional["ColdPage"]:
    """The cold-page method object for a configuration whose window the level path runs; None otherwise (the
    cold-page method without the window is pressure only and has no object).

    ``always``: main's cold-page compression configured ALONE runs as this method
    (``pyexecutor/kv_cache/level_mix_old_configs.py``): the object is built with or without the window, and
    before the levels are decided (``effective`` None), because the level layout is derived from it. Without
    the window it declares its level and its three cells and decides nothing.

    Called by the executor's builder (``KvCacheCreator._create_kv_cache_compression_manager``, its level-mix
    branch) with the codec provider of the model family, which the object carries: main's two capability
    flags then route it as every level method (handed to the KV cache manager as its codec provider AND
    registered as the executor's KV-cache compression manager).
    """
    if not takes_window(config, effective) and not (always and getattr(config, "algorithm", None) == ALGORITHM):
        return None
    model_config = getattr(getattr(model_engine, "model", None), "model_config", None)
    method = ColdPage(
        config, pretrained_config=getattr(model_config, "pretrained_config", None), model_engine=model_engine
    )
    method.codec_provider = codec_provider
    method.typical_request_tokens = getattr(kv_cache_config, "avg_seq_len", None)
    return method


# ---- the method -------------------------------------------------------------------------------------------------


class ColdPage(KvLevelPolicy):
    """Cold page offloading with the first N / last N window: the kept blocks leave the GPU as they are.

    Declarations (read off the object before the manager builds its levels): the levels ``host.hi`` and
    ``host.lo``; the cells of the module docstring; no transfer (this method never moves a page: memory
    pressure does, and it follows the marks).

    The rule that writes the marks runs at the decision points between two steps, for every running request
    of the pass:

    - ``on_generation_step_begin`` (every pass, after the step's blocks were allocated and before its
      forward): a block that was just allocated is the newest of its request, so it is marked before memory
      pressure can ever see it;
    - ``on_step_end`` (every pass, after the commits): the tail moved on, so the blocks that left it lose the
      mark, and the kept blocks are asserted again (a block that was committed, or copied for a partly reused
      prefix, is a page of its own);
    - ``on_request_resumed``: the pages are back in gpu.hi; a request seen for the first time clears what an
      earlier request left outside this request's own window (the old tail of the prompt it reuses);
    - ``on_request_suspended``: one more look, with the tokens the request has computed by then. Under the
      overlap loop the scheduler of the next pass can suspend a request before the step end of the pass that
      prefilled it is delivered; its blocks then still carry the marks of that pass's step begin (every block
      was its newest), and memory pressure would take the whole prompt to host.hi;
    - the request's last decision point (``on_request_last_step``, the framework's hook for a request that
      finished: delivered while the KV cache is still open and after the last step was committed; its default
      is this class's ``on_step_end`` for the one request). A request that ends in the pass that prefilled it
      was looked at only before that pass, when it had no history yet and every block was its newest.

    A mark is one per page, and requests that share a prefix share its pages: when a look clears marks, the
    kept blocks of every other request the method still tracks (running or suspended) are asserted again, so
    a request never takes a mark away that another one needs (main keeps them: its high layers hold a page
    per request that needs it).

    Nothing moves in any of them, nothing makes room, and nothing waits.
    """

    requires_levels = (HOST_LO,)
    transition_overrides: Mapping[Tuple[str, str], str] = {
        (GPU_HI, HOST_LO): "pressure",  # what leaves the GPU is quantized: the pressure cell of gpu.hi
        (HOST_LO, GPU_HI): "return",  # and decoded when a request needs it (no low GPU level to read in)
        (DISK_LO, GPU_HI): "return",
    }
    #: The level the marked pages go to (the pressure target written on them).
    kept_level = HOST_HI

    def __init__(self, config, *, pretrained_config=None, model_engine=None) -> None:
        super().__init__(config, pretrained_config=pretrained_config, model_engine=model_engine)
        window = window_of(config)
        self.has_window = window is not None
        self.first_n, self.last_n = window if window is not None else (0, 0)
        if self.has_window:
            # With the window the method also builds host.hi, and the base default's cell gpu.hi -> host.hi
            # stays beside the method's own pressure cell, for the pages that carry host.hi as their target.
            self.requires_levels = (HOST_HI, HOST_LO)
            self.transition_overrides = {**type(self).transition_overrides, (GPU_HI, HOST_HI): PAGE_PRESSURE}
        #: keep_quantized_on_gpu (the cold page without re-quantization): the manager builds gpu.lo and generates
        #: its cells (pyexecutor/kv_cache/level_mix_old_configs.cold_page_layout); the object declares the level.
        self.keeps_on_gpu = bool(getattr(config, "keep_quantized_on_gpu", False))
        if self.keeps_on_gpu:
            self.requires_levels = (GPU_LO,)
            self.transition_overrides = {}
            self.kernel_reads = (GPU_HI, GPU_LO)
        #: Tokens of a typical request, for the default shares (``kv_cache_config.avg_seq_len``); None = half
        #: the longest request, as main sizes the two pools of its mixed precision.
        self.typical_request_tokens: Optional[int] = None
        #: The method's default low-precision share of the host and of the disk, known once a plan was built
        #: with this object (they depend on what the manager knows); and the shares that plan was built with.
        self._default_lo: Dict[str, float] = {}
        self.planned_lo_fraction: Dict[str, float] = {}
        self.first_blocks = 0  # blocks [0, first_blocks) hold the kept head; completed by bind_level_api
        self.keep_last = self.last_n  # last N plus the tail speculative decoding may take back
        self._marked_groups: Optional[List[int]] = None  # the layer groups whose pages take the mark
        # Request id -> (the window at its last commit point, its tail: two block ranges) at its last look.
        self._tail: Dict[int, Tuple[range, range]] = {}
        self.marks_restored = 0  # pages another request's look had cleared and this method marked again
        self.syncs = 0
        self.marks_set = 0  # pages whose target became host.hi
        self.marks_cleared = 0  # pages that lost it (their block left the tail)

    # ---- the shares of the levels -------------------------------------------------------------------------------

    def kept_tokens(self, tokens_per_block: int, rewind_tail_tokens: int = 0) -> int:
        """The most tokens of one request that sit in kept blocks: the whole blocks of the head, and the whole
        blocks the tail window can span (it starts anywhere in a block, and the block being written counts)."""
        per_block = max(1, int(tokens_per_block))
        head_blocks = -(-self.first_n // per_block)
        tail_blocks = -(-(self.last_n + int(rewind_tail_tokens) + 1) // per_block) + 1
        return (head_blocks + tail_blocks) * per_block

    @staticmethod
    def admitted_tokens(manager: "KVCacheManagerV2") -> Optional[int]:
        """The longest request ``manager`` can admit, in tokens: a request must fit gpu.hi by itself, and this
        method builds no low GPU level, so gpu.hi is the whole GPU KV budget (the manager's own answer for
        "the tokens this quota holds", ``_max_tokens_for_gpu_quota``), and never more than ``max_seq_len``.
        None for a manager that knows neither (a stand-in)."""
        longest = int(getattr(manager, "max_seq_len", 0) or 0)
        quota = getattr(manager, "_level_mix_gpu_quota", None)
        tokens_for = getattr(manager, "_max_tokens_for_gpu_quota", None)
        if not quota or tokens_for is None:
            return longest or None
        kv_cache_config = getattr(manager, "_level_mix_kv_cache_config", None)
        utilisation = float(getattr(kv_cache_config, "max_util_for_resume", 1.0) or 1.0)
        held = float(tokens_for(int(quota), utilisation))
        if held != held or held == float("inf"):  # no page is paid per token (sliding windows only)
            return longest or None
        held = max(1, int(held + 0.5))
        return min(longest, held) if longest else held

    def high_share(self, tokens_per_block: int, typical_tokens: int, rewind_tail_tokens: int = 0) -> float:
        """The method's default share of a hardware below the GPU for its HIGH level (the kept blocks).

        A typical request of ``typical_tokens`` keeps ``kept_tokens`` of them in high precision; a low page
        takes ``LOW_PAGE_PER_HIGH_PAGE`` of the bytes of a high one. The share is the part of that request's
        bytes below the GPU that is high precision, so a host that holds some number of typical requests holds
        their kept blocks and their other blocks together. Shorter requests fill the high level first, longer
        ones the low level; ``kv_cache_config.level_mix.host_lo_fraction`` pins another split.
        """
        typical = max(1, int(typical_tokens))
        kept = min(1.0, self.kept_tokens(tokens_per_block, rewind_tail_tokens) / typical)
        high = kept / (kept + (1.0 - kept) * LOW_PAGE_PER_HIGH_PAGE)
        return min(MAX_HIGH_SHARE, max(MIN_HIGH_SHARE, high))

    @property
    def default_lo_fraction(self) -> Mapping[str, Optional[float]]:
        """The method's own default shares, as ``{hardware: low-precision share}`` (the attribute every level
        method states its shares with, ``level_mix_wiring.method_default_shares``; what the user writes in
        ``kv_cache_config.level_mix`` pins a share). No low GPU level. For the host and the disk the value
        depends on what the manager knows (tokens per block, the typical request), so it is None ("not decided
        by the method yet") until a plan was built with this object (``plan_settings``)."""
        shares: Dict[str, Optional[float]] = {"gpu": None if self.keeps_on_gpu else 0.0, "host": None, "disk": None}
        shares.update(self._default_lo)
        return shares

    def plan_settings(self, settings: object, manager: "KVCacheManagerV2") -> object:
        """The settings the level plan of ``manager`` is built from (``level_mix_wiring.level_plan`` calls
        this for the level method a manager was built with): the user's, with this method's default shares
        for what the user left out (``LevelMixSettings.default_lo_fraction``; ``level_mix.resolve_settings``
        pins what the user gave and says where each share comes from).

        The host's default: ``1 - high_share(...)``. The disk's default: the host's share (the user's when
        given), so that a kept block keeps its precision when it leaves the host. Settings of another layout
        than the cold-page one are returned as they are (the method then finds its levels missing when it is
        bound).
        """
        if not self.has_window or getattr(settings, "mode", None) != "cold_page":
            return settings
        from tensorrt_llm.logger import logger

        from ...pyexecutor.kv_cache.level_mix import Hardware

        given = {
            Hardware(hardware): float(value)
            for hardware, value in dict(settings.lo_fraction).items()
            if value is not None
        }
        per_block = int(manager.tokens_per_block)
        rewind = int(getattr(manager, "max_draft_len", 0) or 0) + int(getattr(manager, "num_extra_kv_tokens", 0) or 0)
        typical = self.typical_request_tokens
        typical_from = "kv_cache_config.avg_seq_len"
        if typical is None:
            typical = max(1, int(manager.max_seq_len) // 2)
            typical_from = "max_seq_len / 2"
        # A request must fit gpu.hi by itself, so no request is longer than what gpu.hi holds: a typical
        # request is at most that (the user's avg_seq_len), and half of it when it is derived (main's "half
        # the longest request", with the longest request that can be admitted). A host split sized for
        # requests that are never admitted would leave host.hi too small for the kept blocks of the requests
        # that run.
        admitted = self.admitted_tokens(manager)
        if admitted is not None:
            bound = admitted if self.typical_request_tokens is not None else max(1, admitted // 2)
            if typical > bound:
                typical = bound
                typical_from = (
                    f"the {admitted} tokens gpu.hi holds of one request: a longer request is never admitted"
                    if self.typical_request_tokens is not None
                    else f"half of the {admitted} tokens gpu.hi holds of one request, the longest that is admitted"
                )
        default = 1.0 - self.high_share(per_block, typical, rewind)
        host = given.get(Hardware.HOST, default)
        disk = given.get(Hardware.DISK, host)
        self._default_lo = {"host": default, "disk": host}
        self.planned_lo_fraction = {"gpu": 0.0, "host": host, "disk": disk}
        logger.info(
            f"Cold-page window (first {self.first_n}, last {self.last_n} tokens kept unquantized below the GPU): "
            f"host.hi takes {1 - host:.4f} of the host cache ("
            f"{'given' if Hardware.HOST in given else 'default of the cold-page method'}), host.lo {host:.4f}; "
            f"the disk, when one is built: disk.hi {1 - disk:.4f} ("
            f"{'given' if Hardware.DISK in given else 'the share of the host'}). The default is sized for a "
            f"typical request of {typical} tokens ({typical_from}) in blocks of {per_block}: at most "
            f"{self.kept_tokens(per_block, rewind)} of its tokens sit in kept blocks. The longest request is "
            "unchanged: a request must fit gpu.hi by itself, and this method builds no low GPU level."
        )
        if self.typical_request_tokens is None and Hardware.HOST not in given:
            # Main's own warning for the two pools of its mixed precision, for the same reason.
            logger.warning(
                "kv_cache_config.avg_seq_len is not set; sizing the high-precision host level of the cold-page "
                f"window for {typical} tokens per request ({typical_from}; {1 - host:.4f} of the host cache). "
                "Set avg_seq_len to the workload's typical sequence length, or pin "
                "kv_cache_config.level_mix.host_lo_fraction, for an accurate split: when host.hi is too small "
                "for the requests that run, the kept head of an older prompt is dropped from it first, and a "
                "prompt without its first block cannot be reused."
            )
        if hasattr(settings, "default_lo_fraction"):
            return replace(settings, default_lo_fraction=dict(self.default_lo_fraction))
        # Settings without the field of the default shares: the shares are written out.
        return replace(settings, lo_fraction={**given, Hardware.HOST: host, Hardware.DISK: disk})

    # ---- binding ------------------------------------------------------------------------------------------------

    def bind_level_api(self, api) -> None:
        """
        Raises:
            ValueError: A level the window needs is not built (the shares gave ``host.hi`` or ``host.lo`` no
                bytes), or the manager's matrix does not have the two pressure cells of gpu.hi.
            NotImplementedError: The installed native manager cannot write a pressure target on a page.
        """
        super().bind_level_api(api)
        if not self.has_window:
            return
        per_block = int(api.tokens_per_block)
        self.first_blocks = -(-self.first_n // per_block)
        self.keep_last = self.last_n + int(api.rewind_tail_tokens)
        problems = []
        if api.transition(GPU_HI, HOST_LO)[0] not in ("pressure", "both"):
            problems.append(f"{GPU_HI}->{HOST_LO} is {api.transition(GPU_HI, HOST_LO)[0]!r}, not the pressure cell")
        if api.transition(GPU_HI, self.kept_level)[0] != PAGE_PRESSURE:
            problems.append(
                f"{GPU_HI}->{self.kept_level} is {api.transition(GPU_HI, self.kept_level)[0]!r}, not {PAGE_PRESSURE!r}"
            )
        if problems:
            raise ValueError(
                "the cold-page window needs both pressure cells of gpu.hi in the manager's transition matrix "
                "(what is not kept is quantized into host.lo; a kept block's page carries host.hi as its "
                "pressure target), but " + "; ".join(problems) + "."
            )
        if not api.pressure_target_available():
            raise NotImplementedError(
                "the cold-page window (kv_cache_compression_config.mixed_precision_first_n / last_n with "
                "kv_cache_config.level_mix) needs a native KV cache manager whose pages can carry their own "
                "pressure target (kv_cache.set_block_pressure_target); the installed one has none."
            )
        kept = api.level_names.index(self.kept_level)
        self._marked_groups = [
            int(group.index) for group in api.layer_groups() if group.kind == MARKED_KIND and group.holds[kept]
        ]
        if not self._marked_groups:
            from tensorrt_llm.logger import logger

            logger.warning(
                "kv_cache_compression_config.mixed_precision_first_n / last_n has no effect on this KV cache "
                f"manager: none of its layer groups is attention with full history that holds slots in "
                f"{self.kept_level}."
            )

    # ---- the decision points ------------------------------------------------------------------------------------

    def on_generation_step_begin(self, scheduled_batch, **kwargs) -> None:
        """Every pass, before the forward: the blocks this step allocated are the newest of their request."""
        if not self._marks():
            return
        for request in scheduled_batch.all_requests():
            if not getattr(request, "is_dummy_request", False) and self.kv.is_running(request):
                self._sync(request)

    def on_step_end(self, requests: Sequence[object], step: Optional[object] = None, **kwargs) -> None:
        """Every pass, after the commits: clear what left the tail, assert the kept blocks again."""
        super().on_step_end(requests, step)
        if not self._marks():
            return
        for request in requests:
            if self.kv.is_running(request):
                self._sync(request)

    def on_request_resumed(self, request: RequestRef, **kwargs) -> None:
        """The request's pages are back in gpu.hi (a note: nothing moves): its kept blocks are asserted, and
        at its first look the marks an earlier request left outside its own window are cleared."""
        if self._marks() and self.kv.is_running(request):
            self._sync(request)

    def on_request_suspended(self, request: RequestRef, **kwargs) -> None:
        """The request was suspended (a note: nothing moves; its pages are still in gpu.hi and memory pressure
        may take them from now on): one more look, with the tokens it has computed by now. The executor has
        advanced ``context_current_position`` past the chunk whose forward it launched before the next pass
        is scheduled, also when that pass's update (and its step end) was not delivered yet."""
        if self._marks() and self.kv.num_blocks(request):
            self._sync(request, computed_tokens=int(getattr(request, "context_current_position", 0) or 0))

    # (The last look at a request that ends is the framework's ``on_request_last_step``: the executor ends a
    # request between the KV cache manager's update of the step and the step end of the compression manager,
    # so without it the marks of a finished request would be those of the BEGIN of its last pass; for a
    # request that ends in the pass that prefilled it that is its whole prompt, which would then leave the
    # GPU unquantized. The default body calls ``on_step_end`` above for the one request.)

    def forget_request(self, request_id: int) -> None:
        """The request is forgotten (its KV cache is closed, or is being closed). The marks stay on the pages:
        a later request that reuses the prompt finds the kept head marked, and the last window of a finished
        conversation stays unquantized, as on main."""
        super().forget_request(request_id)
        self._tail.pop(request_id, None)

    def stats(self) -> Dict[str, Any]:
        return {
            "cold_page_window": [self.first_n, self.last_n],
            "cold_page_window_syncs": self.syncs,
            "cold_page_window_marks_set": self.marks_set,
            "cold_page_window_marks_cleared": self.marks_cleared,
        }

    # ---- the rule -----------------------------------------------------------------------------------------------

    def _marks(self) -> bool:
        return self.has_window and self.kv is not None and bool(self._marked_groups)

    def kept_blocks(self, history_tokens: int, num_blocks: int) -> Tuple[range, range]:
        """Main's rule: the blocks of the kept head and of the kept tail of a request with ``history_tokens``
        tokens of history and ``num_blocks`` blocks (the tail starts where the head ends at the earliest)."""
        head = min(self.first_blocks, num_blocks)
        tail_start = max(0, int(history_tokens) - self.keep_last) // int(self.kv.tokens_per_block)
        tail_start = min(num_blocks, max(head, tail_start))
        return range(0, head), range(tail_start, num_blocks)

    def commit_window(self, history_tokens: int, committed_tokens: int, head: range, tail: range) -> range:
        """The blocks of the window that ends where the request's blocks were last committed, between its head
        and its tail; empty while the commits keep up with the history (the tail then covers them).

        A later request resumes at a commit point. While the commits lag the history by a block or more (a
        manager that commits a prompt at its snapshot points; a reuse policy that commits the prompt only),
        the last N before that point are not in the tail any more, and main brings exactly them back in
        high precision."""
        per_block = int(self.kv.tokens_per_block)
        committed = int(committed_tokens)
        if committed <= 0 or committed + per_block > int(history_tokens):
            return range(tail.start, tail.start)
        start = max(head.stop, max(0, committed - self.keep_last) // per_block)
        return range(start, max(start, min(tail.start, -(-committed // per_block))))

    def _sync(self, request: RequestRef, computed_tokens: int = 0) -> None:
        """Make the marks of one request those of its kept blocks now. ``computed_tokens``: tokens of the
        request whose forward was launched, when the KV cache manager was not told of them yet."""
        request_id = request_id_of(request)
        num_blocks = int(self.kv.num_blocks(request))
        history = max(int(self.kv.history_tokens(request)), int(computed_tokens))
        head, tail = self.kept_blocks(history, num_blocks)
        commit = self.commit_window(history, self.kv.num_committed_tokens(request), head, tail)
        first = commit.start if len(commit) else tail.start  # the first kept block after the head
        seen = self._tail.get(request_id)
        if seen is None:
            # First look: whatever an earlier request left marked between this request's head and tail (the
            # old tail of the prompt it reuses) is outside its window.
            stale = [block for block in range(head.stop, tail.start) if block not in commit]
        else:
            # The windows only move forward; a rewind that took blocks away shortened what was marked. What
            # was kept at the last look and is not now: before the first kept block, and between the window
            # at the commit point and the tail.
            before = seen[0].start if len(seen[0]) else seen[1].start
            stale = list(range(max(head.stop, min(before, first)), first))
            stale += [
                block
                for block in range(max(first, min(seen[1].start, tail.start)), tail.start)
                if block not in commit
            ]
        self.syncs += 1
        if stale:
            self.marks_cleared += self.kv.set_pressure_target(
                request_id, stale, None, layer_groups=self._marked_groups
            )
        kept = [*head, *commit, *tail]
        if kept:
            self.marks_set += self.kv.set_pressure_target(
                request_id, kept, self.kept_level, layer_groups=self._marked_groups
            )
        self._tail[request_id] = (commit, tail)
        if stale:
            self._restore_marks_of_others(request_id, stale)

    def _restore_marks_of_others(self, request_id: int, cleared: Sequence[int]) -> None:
        """A mark is one per page and a shared prefix is shared pages: put back the marks this request's
        look cleared on blocks another tracked request (running or suspended) keeps. A request that holds
        another page at that ordinal gets the mark it should have anyway."""
        lowest, highest = cleared[0], cleared[-1]
        cleared_blocks = None
        for other, (commit, tail) in self._tail.items():
            if other == request_id:
                continue
            candidates = [
                block
                for kept in (commit, tail)
                for block in range(max(kept.start, lowest), min(kept.stop, highest + 1))
            ]
            if not candidates:
                continue
            if cleared_blocks is None:
                cleared_blocks = set(cleared)
            needed = [block for block in candidates if block in cleared_blocks]
            if needed:
                self.marks_restored += self.kv.set_pressure_target(
                    other, needed, self.kept_level, layer_groups=self._marked_groups
                )
