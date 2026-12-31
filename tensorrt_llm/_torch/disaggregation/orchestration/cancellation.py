# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Request-level cancellation agreement, independent of backend evidence collection."""

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Literal, Sequence

from tensorrt_llm.bindings import LlmRequestState

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest


class ReceiveCancellation(Enum):
    """Logical cancellation disposition; no member authorizes memory reuse."""

    NOT_HANDLED = "not_handled"
    PENDING = "pending"
    CANCELLED = "cancelled"
    FAILED = "failed"


def has_observed_transfer_timeout(request: "LlmRequest") -> bool:
    """Return whether the executor or either runtime observed a transfer timeout."""
    return (
        getattr(request, "py_kv_transfer_timed_out", False) is True
        or getattr(request, "kv_cache_transfer_timed_out", False) is True
        or getattr(request, "py_kv_transfer_committed_cause", None) == "timeout"
    )


def transfer_failure_cause(
    request: "LlmRequest", *, include_native_error: bool = True
) -> Literal["timeout", "error"] | None:
    """Return the transfer failure cause, with a deadline taking precedence.

    Args:
        request: The request that carries the runtime's transfer evidence.
        include_native_error: Include the native failure flag outside the status poll.
            Cancellation accounting leaves native failures to that poll.
    """
    if has_observed_transfer_timeout(request):
        return "timeout"
    if getattr(request, "py_kv_transfer_committed_cause", None) == "error" or (
        include_native_error and getattr(request, "kv_cache_transfer_failed", False) is True
    ):
        return "error"
    return None


def retired_receive_failed(request: "LlmRequest") -> bool:
    """A failed cancellation vote or bridge disposition can precede the request state update."""
    return (
        getattr(request, "py_kv_receive_cancel_outcome", None) is ReceiveCancellation.FAILED
        or getattr(request, "py_kv_receive_cancel_disposition", None) is ReceiveCancellation.FAILED
    )


def cancelled_receive_failed(request: "LlmRequest") -> bool:
    """Classify an admitted receive even if cancellation precedes the state update."""
    return (
        getattr(request, "state", None) == LlmRequestState.DISAGG_TRANS_ERROR
        or transfer_failure_cause(request) is not None
        or retired_receive_failed(request)
    )


@dataclass(frozen=True)
class ReceiveCancellationVote:
    """Facts supplied by one qualified owner after closing further admission."""

    prior_failure: bool
    access_ended: bool
    timed_out: bool = False
    backend_failed: bool = False
    peer_cancelled: bool = False


def agree_receive_cancellation(
    committed: ReceiveCancellation,
    votes: Sequence[ReceiveCancellationVote | None],
) -> tuple[ReceiveCancellation, bool]:
    """Commit one logical outcome and separately agree physical retirement.

    Args:
        committed: PENDING until the first complete vote; terminal afterwards.
        votes: One entry per required participant; None means no vote yet.

    Returns:
        The immutable logical outcome and whether every participant supplied
        access-end evidence. The binding must still close its real owners.

    Raises:
        ValueError: An unsupported request was included in agreement.
    """
    if committed is ReceiveCancellation.NOT_HANDLED:
        raise ValueError("Unsupported cancellation cannot enter group agreement")
    if not votes or any(vote is None for vote in votes):
        return committed, False
    present = [vote for vote in votes if vote is not None]
    if committed is ReceiveCancellation.PENDING:
        committed = (
            ReceiveCancellation.FAILED
            if any(vote.prior_failure for vote in present)
            else ReceiveCancellation.CANCELLED
        )
    return committed, all(vote.access_ended for vote in present)
