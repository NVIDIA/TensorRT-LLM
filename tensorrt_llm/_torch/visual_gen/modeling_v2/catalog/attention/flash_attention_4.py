# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import contextvars
import importlib.metadata
import os
import threading
from collections.abc import Callable, Iterator

import torch

from tensorrt_llm._torch.cute_dsl_utils import (
    FA_DISABLE_2CTA_ENV,
    fa4_import_with_2cta_off,
    load_flash_attn_cute_forward,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm.logger import logger

from ._key_padding import AttentionOpWrapper, KeyPadding

_flash_attn_fwd_import_error = None
try:
    with fa4_import_with_2cta_off():
        _flash_attn_fwd = load_flash_attn_cute_forward()
except (AttributeError, ImportError, OSError) as e:
    _flash_attn_fwd = None
    _flash_attn_fwd_import_error = e


# FA4 releases whose forward reads its 2-CTA default only through
# ``utils._get_disable_2cta_default(is_fwd=True)``, which the hook below wraps.
_FA4_2CTA_HOOK_VERSIONS = frozenset({"4.0.0b19", "4.0.0b43"})

# True only inside ``_fa4_forward_policy(True)``. A ContextVar is per thread and per task, so the
# forward default it lifts is seen by the calls in that block and by no other caller of FA4.
_fa4_forward_2cta: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "trtllm_fa4_forward_2cta", default=False
)
_fa4_hook_lock = threading.Lock()
_fa4_hook_state: list[bool] = []  # [installed], once decided


def _install_fa4_2cta_hook() -> bool:
    """Wrap FA4's forward 2-CTA getter once; True when the wrapper is in place.

    FA4's private ``utils`` module is imported for a listed release only. When the getter cannot
    be wrapped, the loaded forward stays usable under the 2-CTA setting FA4 read at import.
    """
    with _fa4_hook_lock:
        if _fa4_hook_state:
            return _fa4_hook_state[0]
        reason = None
        try:
            version = importlib.metadata.version("flash-attn-4")
        except importlib.metadata.PackageNotFoundError:
            version = None
        if version not in _FA4_2CTA_HOOK_VERSIONS:
            reason = (
                f"flash-attn-4 {version or '(no package metadata)'} is not one of "
                f"{sorted(_FA4_2CTA_HOOK_VERSIONS)}"
            )
        else:
            try:
                from flash_attn.cute import utils as fa_utils
            except (AttributeError, ImportError, OSError) as e:
                fa_utils, missing = None, f"flash_attn.cute.utils: {e}"
            else:
                missing = "flash_attn.cute.utils._get_disable_2cta_default is missing"
            original = getattr(fa_utils, "_get_disable_2cta_default", None)
            if original is None:
                reason = (
                    f"the 2-CTA getter of flash-attn-4 {version} could not be wrapped ({missing})"
                )
            else:

                def _get_disable_2cta_default(is_fwd: bool = False) -> bool:
                    # The scope lifts only the import-time default; FA4's CUDA 12 veto stays.
                    if is_fwd and _fa4_forward_2cta.get():
                        return bool(getattr(fa_utils, "_fa_disable_2cta_cuda12", False))
                    return original(is_fwd)

                fa_utils._get_disable_2cta_default = _get_disable_2cta_default
        if reason is not None:
            logger.warning(
                f"{reason}: two_cta=True has no effect, and every FA4 forward keeps the 2-CTA "
                f"setting FA4 read at import ({FA_DISABLE_2CTA_ENV})."
            )
        installed = reason is None
        _fa4_hook_state.append(installed)
        return installed


# Decided once, when this module is imported: whether FA4's getter is wrapped does not depend on
# which caller asks for the 2-CTA forward first. Outside a two_cta block the wrapper returns what
# FA4's own getter returns.
if _flash_attn_fwd is not None:
    _install_fa4_2cta_hook()


def _two_cta_lift_available() -> bool:
    """FA4 is loaded, the operator has not set ``FA_DISABLE_2CTA=1``, and the getter hook is in place."""
    return bool(
        _flash_attn_fwd is not None
        and os.environ.get(FA_DISABLE_2CTA_ENV) != "1"
        # Decided at import; the call (and its lock) is for a module whose FA4 was swapped since.
        and (_fa4_hook_state[0] if _fa4_hook_state else _install_fa4_2cta_hook())
    )


@contextlib.contextmanager
def _fa4_forward_policy(two_cta: bool) -> Iterator[None]:
    """Let the FA4 forwards queued in this block use FA4's 2-CTA kernels when ``two_cta``.

    This package imports FA4 with its 2-CTA kernels off (``fa4_import_with_2cta_off``). The block
    lifts that default for its own thread or task only; an operator's ``FA_DISABLE_2CTA=1`` and
    FA4's CUDA 12 veto still apply, and FA4 still applies its shape rules.
    """
    lift = bool(two_cta and _two_cta_lift_available())
    # Every block sets its own value, so a call nested in another call's block sees its own.
    token = _fa4_forward_2cta.set(lift)
    try:
        yield
    finally:
        _fa4_forward_2cta.reset(token)


def _fa4_2cta_forward_enabled() -> bool:
    """Whether FA4's forward may use its 2-CTA kernels for the current call.

    False only when FA4's policy reads one-CTA (or FA4 did not load): the round and key-split
    rules below model the one-CTA forward. A loaded FA4 whose policy cannot be read answers True,
    so those rules keep every call single.
    """
    if _flash_attn_fwd is None:
        return False
    try:
        from flash_attn.cute import utils as fa_utils
    except (AttributeError, ImportError, OSError):
        return True
    get_default = getattr(fa_utils, "_get_disable_2cta_default", None)
    if get_default is None:
        # Such a build fixed its policy when it was imported. Use the flag it kept then; without
        # one the policy is unknown, so the one-CTA rules below do not apply and every call stays
        # single.
        disabled = getattr(fa_utils, "_fa_disable_2cta_enabled", None)
        return not disabled if isinstance(disabled, bool) else True
    return not get_default(is_fwd=True)


# GPUs whose FA4 one-CTA forward the round and key-split rules below model.
_FA4_ONE_CTA_MODEL_CAPABILITIES = ((10, 0), (10, 3))  # SM100, SM103
_FA4_ONE_CTA_MODEL_NAMES = " and ".join(
    f"SM{major}{minor}" for major, minor in _FA4_ONE_CTA_MODEL_CAPABILITIES
)
# Query rows one FA4 CTA owns on SM100-class GPUs for a non-causal call longer than one tile: two
# 128-row tiles.
_FA4_SM100_QUERY_ROWS_PER_CTA = 256
# FA4 splits keys into ranges of whole 128-key tiles; the tail split is kept to more than four.
_FA4_MIN_KEY_ROWS_TO_SPLIT = 4 * 128 + 1
# Key ranges the tail call requests per head. The count is fixed, so a split tail's result depends
# on neither the head count nor the SM count; (head, range) blocks beyond the SM count queue.
_FA4_TAIL_KEY_SPLITS = 16


def _tail_split_rows(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> int:
    """Return the query rows of the first of two FA4 calls, or 0 to keep a single call.

    FA4 gives every (head, 256 query rows) block to one persistent CTA, so a call takes
    ``ceil(heads * ceil(Sq / 256) / SMs)`` rounds. When the blocks of the partial last 256 rows
    push the call into one more round, that round runs on at most ``heads`` of the SMs and costs
    as much as a full one. Those few rows are cheaper as a second call whose keys are split into
    ranges, which puts the idle SMs to work. This rule decides when two calls save a round; the
    caller requests the tail's key ranges. The split is kept to the measured cases: the heads
    fill at most half of the SMs and the keys span more than four 128-key tiles. Every row still
    attends to the same keys; the split rows accumulate over key ranges in FP32 before the single
    rounding to the output dtype.

    The 256-rows-per-CTA model is that of FA4's one-CTA forward on SM100 and SM103: the 2-CTA
    forward and other architectures keep a single call.
    """
    if causal or q.size(0) != 1 or q.size(2) != k.size(2) or not q.is_cuda:
        return 0
    # FA4 overrides a requested split count when the value head dimension differs from the query's.
    if v.size(3) != q.size(3):
        return 0
    # FA4 serves head dimensions above 128 with kernels that have other key-length and split rules.
    if (
        q.size(3) > 128
        or torch.cuda.get_device_capability(q.device) not in _FA4_ONE_CTA_MODEL_CAPABILITIES
    ):
        return 0
    if _fa4_2cta_forward_enabled():
        return 0
    rows = _FA4_SM100_QUERY_ROWS_PER_CTA
    seq_q = q.size(1)
    main_rows = seq_q - seq_q % rows
    if main_rows == 0 or main_rows == seq_q:
        return 0
    num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    heads = q.size(2)
    # The measured cases: the heads fill at most half of the SMs, more than four key tiles.
    if 2 * heads > num_sms or k.size(1) < _FA4_MIN_KEY_ROWS_TO_SPLIT:
        return 0
    main_blocks = heads * (main_rows // rows)
    rounds_main = -(-main_blocks // num_sms)
    rounds_single = -(-(main_blocks + heads) // num_sms)
    return main_rows if rounds_main < rounds_single else 0


def _splits_keys(heads: int, query_rows: int, key_rows: int, num_sms: int) -> bool:
    """Whether FA4's one-CTA forward on SM100 or SM103 splits the keys of a non-causal call on its own.

    FA4's rule (``num_splits_heuristic``): a call with more than four 128-key tiles whose
    (head, 256 query rows) blocks fill at most half of the SMs runs every block once per key
    range on the idle SMs and adds the ranges up in FP32, ``SMs // blocks`` ranges at most.
    """
    query_blocks = heads * -(-query_rows // _FA4_SM100_QUERY_ROWS_PER_CTA)
    return key_rows >= _FA4_MIN_KEY_ROWS_TO_SPLIT and num_sms // query_blocks >= 2


def _apart_adds_a_round(heads: int, query_rows: int, num_sms: int) -> bool:
    """Whether two calls, the last head apart, take more FA4 rounds than one call over all heads.

    A call of ``blocks`` (head, 256 query rows) blocks with one key range takes
    ``ceil(blocks / SMs)`` rounds (see ``_tail_split_rows``), and each call rounds up on its
    own. With ``B`` blocks a head the two calls take ``ceil((heads - 1) * B / SMs) +
    ceil(B / SMs)`` rounds against ``ceil(heads * B / SMs)``: never fewer, and one more unless
    the partial rounds of the two groups add up to more than one round or one of them is
    whole. They are equal when ``B`` is a multiple of the SM count. As in
    ``_tail_split_rows``, these are the rounds of FA4's one-CTA forward only.
    """
    blocks = -(-query_rows // _FA4_SM100_QUERY_ROWS_PER_CTA)
    apart = -(-(heads - 1) * blocks // num_sms) + -(-blocks // num_sms)
    return apart > -(-heads * blocks // num_sms)


# The decline when FA4's one-CTA forward is not confirmed for the call.
_TWO_CTA_DECLINE = (
    "FA4's forward may use its 2-CTA kernels for this call (two_cta=True, "
    f"{FA_DISABLE_2CTA_ENV}=0 when FA4 was imported, or an FA4 policy that could not be read), "
    "and FA4's key split is known for its one-CTA forward only"
)


def _last_head_apart_changes_bits(q: torch.Tensor, k: torch.Tensor) -> str | None:
    """Why ``_run_fa4_last_head_apart`` would not return the bits of ``_run_fa4``, or None.

    The two head groups always keep one key range per row. The single call does so unless
    FA4 splits its keys, which happens for short sequences only: then the same values are
    added up in another order. A call that takes the tail split of its query rows never
    splits the keys of its main call (the main blocks alone fill more than half of the SMs),
    and its tail call is the same call on both paths, so all query rows are counted here.
    Reads the shapes, the GPU model and FA4's forward 2-CTA setting for this call (the
    caller's ``two_cta`` and the operator's setting) only: ranks that share them answer alike.
    A call with no query rows or no heads is declined. FA4 has no kernel for a tensor that is
    not on a GPU, so there is nothing to decline for one.
    """
    if not q.is_cuda:
        return None
    if _fa4_2cta_forward_enabled():
        return _TWO_CTA_DECLINE
    if torch.cuda.get_device_capability(q.device) not in _FA4_ONE_CTA_MODEL_CAPABILITIES:
        return f"FA4's key split is known for {_FA4_ONE_CTA_MODEL_NAMES} only"
    if q.size(0) * q.size(1) * q.size(2) == 0:
        return "a call with no query rows or no heads has no last head to attend apart"
    num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    if _splits_keys(q.size(0) * q.size(2), q.size(1), k.size(1), num_sms):
        return (
            "FA4 splits the keys of a call this short over idle SMs, and the last head "
            "attended apart would add up a row's key ranges in another order"
        )
    return None


def _last_head_apart_decline(q: torch.Tensor, k: torch.Tensor) -> str | None:
    """Why a caller should keep ``_run_fa4`` over ``_run_fa4_last_head_apart``, or None.

    Two reasons, both from the shapes, the GPU model and FA4's forward 2-CTA setting for this
    call only, so ranks that share them answer alike: the single call would give other bits
    (``_last_head_apart_changes_bits``), or the two head groups would take one more FA4 round
    than the single call (``_apart_adds_a_round``, counted over the rows the head groups get:
    all rows, or the main rows when the call takes the tail split). The second is about time
    only: the bits are the same either way. It counts the rounds of FA4's one-CTA forward, so
    with the 2-CTA forward enabled (``_fa4_2cta_forward_enabled``) every call on a GPU keeps
    ``_run_fa4``: ``_last_head_apart_changes_bits`` declines it first.
    """
    reason = _last_head_apart_changes_bits(q, k)
    if reason is not None or not q.is_cuda:
        return reason
    num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    # The last-head-apart path takes values of the query's head dimension only, so q stands in.
    rows = _tail_split_rows(q, k, q, False) or q.size(1)
    if _apart_adds_a_round(q.size(0) * q.size(2), rows, num_sms):
        return (
            "at this length the last head attended apart would take one more FA4 round than "
            "the call over all heads"
        )
    return None


def _call_fa4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    seqused_k: torch.Tensor | None,
    out: torch.Tensor | None = None,
    num_splits: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    # num_splits: 0 lets FA4 decide whether to split the keys over idle SMs, 1 forbids it,
    # more requests that many key ranges.
    output, lse, *_ = _flash_attn_fwd(
        q,
        k,
        v,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size_left=None,
        window_size_right=None,
        learnable_sink=None,
        softcap=0.0,
        pack_gqa=None,
        mask_mod=None,
        block_sparse_tensors=None,
        return_lse=True,
        num_splits=num_splits,
        out=out,
    )
    return output, lse


@torch.compiler.disable
def _run_fa4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    seqused_k: torch.Tensor | None,
    two_cta: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _flash_attn_fwd is None:
        raise ImportError(
            f"FlashAttention 4 is not available. Import error: {_flash_attn_fwd_import_error}"
        ) from _flash_attn_fwd_import_error
    with _fa4_forward_policy(two_cta):
        return _run_fa4_calls(q, k, v, softmax_scale, causal, seqused_k)


def _run_fa4_calls(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    seqused_k: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    main_rows = _tail_split_rows(q, k, v, causal)
    if main_rows == 0:
        return _call_fa4(q, k, v, softmax_scale, causal, seqused_k)
    # Batch 1, so both row ranges of the output are contiguous views, as are q's if q is contiguous.
    output = q.new_empty(q.size(0), q.size(1), q.size(2), v.size(3))
    _, lse_main = _call_fa4(
        q[:, :main_rows], k, v, softmax_scale, causal, seqused_k, out=output[:, :main_rows]
    )
    # The tail always passes key lengths, so padded and pad-free prompts share its two split-KV
    # kernels (tails of up to 128 rows, longer tails) instead of each compiling its own.
    tail_lengths = seqused_k
    if tail_lengths is None:
        tail_lengths = torch.full((q.size(0),), k.size(1), dtype=torch.int32, device=q.device)
    _, lse_tail = _call_fa4(
        q[:, main_rows:],
        k,
        v,
        softmax_scale,
        causal,
        tail_lengths,
        out=output[:, main_rows:],
        num_splits=_FA4_TAIL_KEY_SPLITS,
    )
    return output, torch.cat((lse_main, lse_tail), dim=-1)


@torch.compiler.disable
def _run_fa4_last_head_apart(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    seqused_k: torch.Tensor | None,
    between: Callable[[torch.Tensor], None],
    two_cta: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if _flash_attn_fwd is None:
        raise ImportError(
            f"FlashAttention 4 is not available. Import error: {_flash_attn_fwd_import_error}"
        ) from _flash_attn_fwd_import_error
    with _fa4_forward_policy(two_cta):
        return _run_fa4_last_head_apart_calls(q, k, v, softmax_scale, seqused_k, between)


def _run_fa4_last_head_apart_calls(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    seqused_k: torch.Tensor | None,
    between: Callable[[torch.Tensor], None],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    heads = q.size(2)
    if (
        q.size(0) != 1
        or heads < 2
        or k.size(2) != heads
        or v.size(2) != heads
        or v.size(3) != q.size(3)
    ):
        raise ValueError(
            "FA4 attends the last head apart only for one sequence with at least two heads, as "
            "many key heads as query heads and values of the query's head dimension, got Q "
            f"{tuple(q.shape)}, K {tuple(k.shape)} and V {tuple(v.shape)}."
        )
    first = heads - 1
    # The query rows are split where the single call over all heads splits them, so the tail
    # below is that call's tail, and neither head group gets a tail of its own.
    main_rows = _tail_split_rows(q, k, v, False)
    rows = main_rows or q.size(1)
    # A group of fewer heads leaves SMs idle, which FA4 would fill by splitting the keys. That
    # changes the summation order of a row, and the last head has a whole round to itself
    # anyway, so both groups keep one key range per row, as the call over all heads has
    # whenever its blocks cover more than half of the SMs. Where it has not, the caller keeps
    # the single call (_last_head_apart_decline).
    first_out, _ = _call_fa4(
        q[:, :rows, :first],
        k[:, :, :first],
        v[:, :, :first],
        softmax_scale,
        False,
        seqused_k,
        num_splits=1,
    )
    with _fa4_forward_policy(False):  # the caller's work, not this call's kernels
        between(first_out)
    last = q.new_empty(1, q.size(1), 1, v.size(3))
    _call_fa4(
        q[:, :rows, first:],
        k[:, :, first:],
        v[:, :, first:],
        softmax_scale,
        False,
        seqused_k,
        out=last[:, :rows],
        num_splits=1,
    )
    if main_rows == 0:
        return last, None
    # The tail call of _run_fa4: key lengths always, and the same number of key ranges.
    tail_lengths = seqused_k
    if tail_lengths is None:
        tail_lengths = torch.full((1,), k.size(1), dtype=torch.int32, device=q.device)
    tail, _ = _call_fa4(
        q[:, main_rows:],
        k,
        v,
        softmax_scale,
        False,
        tail_lengths,
        num_splits=_FA4_TAIL_KEY_SPLITS,
    )
    return last, tail


class FlashAttention4(AttentionOpWrapper):
    """FA4 on NHD queries and KV with optional per-sample valid KV lengths.

    Returns NHD output in the query dtype and FP32 logsumexp in [B, Hq, Sq].
    Causal masking aligns the last query with the last valid key.
    """

    ARCHS = frozenset({Arch.SM_100})
    KEY_PADDING = KeyPadding.PREFIX
    CELLS = (
        Cell(
            "BF16 self-attention with padded keys",
            dict(
                dtype=torch.bfloat16,
                sq=67,
                sk=67,
                hq=4,
                hk=4,
                dim=128,
                lengths=(49, 63),
                causal=False,
            ),
        ),
        Cell(
            "FP16 causal cross-attention with GQA",
            dict(dtype=torch.float16, sq=11, sk=27, hq=4, hk=2, dim=64, lengths=None, causal=True),
        ),
        Cell(
            "unmasked BF16 prefill",
            dict(
                dtype=torch.bfloat16, sq=17, sk=17, hq=2, hk=2, dim=64, lengths=None, causal=False
            ),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float,
        causal: bool = False,
        seqused_k: torch.Tensor | None = None,
        two_cta: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """FA4 forward; ``two_cta`` lets this call use FA4's 2-CTA kernels (see ``_fa4_forward_policy``)."""
        if (
            q.dtype not in (torch.float16, torch.bfloat16)
            or q.dtype != k.dtype
            or q.dtype != v.dtype
        ):
            raise ValueError("FA4 requires matching FP16 or BF16 Q/K/V tensors.")
        return _run_fa4(q, k, v, softmax_scale, causal, seqused_k, two_cta)

    def last_head_apart(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float,
        between: Callable[[torch.Tensor], None],
        seqused_k: torch.Tensor | None = None,
        two_cta: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Non-causal self-attention of one sequence with the last head attended apart.

        For a caller that has work to queue between the two head groups, such as returning
        the first group's output while the last head attends. Q/K/V are read through head
        slices of the given tensors, without a copy. Every head gets the values the single
        call computes for it, and the same bits whenever that call keeps one key range per
        row, which it does once its query blocks cover more than half of the SMs. A caller
        that needs the bits asks ``last_head_apart_decline`` first.

        Args:
            q: Queries ``[1, Sq, H, D]`` with at least two heads.
            k: Keys ``[1, Sk, H, D]``.
            v: Values ``[1, Sk, H, Dv]``.
            softmax_scale: Scale of the logits.
            between: Called once with the output of heads ``0 .. H - 2`` right after that
                attention was queued, before the last head's.
            seqused_k: Valid key length ``[1]``, int32, or None for all keys.
            two_cta: Let these calls use FA4's 2-CTA kernels, as in ``__call__``.

        Returns:
            ``(last, tail)``. Without a tail split of the query rows (``tail`` is None),
            ``between`` got ``[1, Sq, H - 1, Dv]`` and ``last`` is the last head's
            ``[1, Sq, 1, Dv]``. With one, ``between`` got the first ``Sq - T`` rows, only the
            same rows of ``last`` are written, and ``tail`` holds the last ``T`` query rows
            of all heads, ``[1, T, H, Dv]``.
        """
        if (
            q.dtype not in (torch.float16, torch.bfloat16)
            or q.dtype != k.dtype
            or q.dtype != v.dtype
        ):
            raise ValueError("FA4 requires matching FP16 or BF16 Q/K/V tensors.")
        return _run_fa4_last_head_apart(q, k, v, softmax_scale, seqused_k, between, two_cta)

    def split_key_available(self) -> bool:
        """Whether ``split_key_forward`` can run in this process."""
        return _flash_attn_fwd is not None

    @torch.compiler.disable
    def split_key_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float,
        seqused_k: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        num_splits: int = _FA4_TAIL_KEY_SPLITS,
        two_cta: bool = False,
    ) -> torch.Tensor:
        """Run a non-causal split-key FA4 call, optionally writing into ``out``.

        Used for short tail query blocks. Splitting keys across idle SMs avoids a partial
        trailing scheduling round.

        Args:
            q: Query tensor with shape ``[B, Sq, H, D]`` in FP16 or BF16.
            k: Key tensor with shape ``[B, Sk, H, D]`` matching ``q.dtype``.
            v: Value tensor with shape ``[B, Sk, H, D]`` matching ``q.dtype``.
            softmax_scale: Attention logit scale factor.
            seqused_k: Optional int32 valid key lengths per batch item.
            out: Optional preallocated output tensor with shape ``[B, Sq, H, D]``.
            num_splits: Number of split-key partitions across SMs.
            two_cta: Whether to enable FA4's 2-CTA forward policy.

        Returns:
            Attention output tensor with shape ``[B, Sq, H, D]`` in ``q.dtype``.
        """
        if (
            q.dtype not in (torch.float16, torch.bfloat16)
            or q.dtype != k.dtype
            or q.dtype != v.dtype
        ):
            raise ValueError("FA4 requires matching FP16 or BF16 Q/K/V tensors.")
        if _flash_attn_fwd is None:
            raise ImportError(
                f"FlashAttention 4 is not available. Import error: {_flash_attn_fwd_import_error}"
            ) from _flash_attn_fwd_import_error
        with _fa4_forward_policy(two_cta):
            output, _ = _call_fa4(
                q,
                k,
                v,
                softmax_scale,
                False,
                seqused_k,
                out=out,
                num_splits=num_splits,
            )
            return output

    def two_cta_forward_available(self) -> bool:
        """Whether a ``two_cta=True`` call can lift FA4's 2-CTA forward in this process.

        False when FA4 is not loaded, ``FA_DISABLE_2CTA=1`` is set, or the installed FA4 is not
        one whose 2-CTA getter this package wraps. FA4's CUDA 12 veto and shape rules still
        apply per call.
        """
        return _two_cta_lift_available()

    def last_head_apart_decline(
        self, q: torch.Tensor, k: torch.Tensor, *, two_cta: bool = False
    ) -> str | None:
        """Why a caller should keep the single call over ``last_head_apart``, or None.

        The single call over all heads splits its keys over idle SMs for short sequences
        (more than four key blocks, query blocks on at most half of the SMs), which the two
        head groups never do: other bits. And at most lengths the two head groups take one
        more FA4 round than the single call: the same bits, later. The rounds are those of
        FA4's one-CTA forward, the default of this module: with the 2-CTA forward enabled
        (``_fa4_2cta_forward_enabled``) every call on a GPU keeps the single call. From the
        shapes, the GPU model and the 2-CTA setting this call sees (``two_cta`` and the
        operator's ``FA_DISABLE_2CTA``) only: ranks that share them answer alike. A call with no
        query rows or no heads is declined.

        Args:
            q: Queries ``[1, Sq, H, D]``.
            k: Keys ``[1, Sk, H, D]``.
            two_cta: The ``two_cta`` the caller passes to both paths.

        Returns:
            None when every head gets the single call's bits in as many FA4 rounds, else the
            reason as a sentence part that does not depend on the shapes.
        """
        with _fa4_forward_policy(two_cta):
            return _last_head_apart_decline(q, k)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float,
        causal: bool = False,
        seqused_k: torch.Tensor | None = None,
        two_cta: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Float64 attention with the op's masking; ignores ``two_cta``, which picks FA4 kernels only."""
        del two_cta
        queries_per_kv = q.size(2) // k.size(2)
        qh = q.transpose(1, 2).double()
        kh = k.transpose(1, 2).double().repeat_interleave(queries_per_kv, dim=1)
        vh = v.transpose(1, 2).double().repeat_interleave(queries_per_kv, dim=1)
        scores = (qh @ kh.transpose(-1, -2)) * softmax_scale
        positions = torch.arange(k.size(1), device=q.device)
        if seqused_k is not None:
            scores = scores.masked_fill(positions >= seqused_k[:, None, None, None], -torch.inf)
        if causal:
            lengths = k.size(1) if seqused_k is None else seqused_k[:, None, None, None]
            query_rows = torch.arange(q.size(1), device=q.device)[:, None]
            scores = scores.masked_fill(positions > query_rows + lengths - q.size(1), -torch.inf)
        output = (scores.softmax(-1).nan_to_num() @ vh).transpose(1, 2)
        return output.to(q.dtype), scores.logsumexp(-1).float()

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float,
        causal: bool = False,
        seqused_k: torch.Tensor | None = None,
        two_cta: bool = False,
    ) -> None:
        """Check devices and key lengths; ignores ``two_cta``, which picks FA4 kernels only."""
        del two_cta
        assert q.device == k.device == v.device
        if seqused_k is not None:
            assert seqused_k.device == q.device
            assert ((seqused_k >= 0) & (seqused_k <= k.size(1))).all(), (
                "valid key lengths must fit the KV sequence"
            )


flash_attention_4 = FlashAttention4()
