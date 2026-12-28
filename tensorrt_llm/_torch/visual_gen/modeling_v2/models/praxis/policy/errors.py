# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Errors of the Praxis-1 policy layer."""


class ObservationError(ValueError):
    """The observation of a request cannot be served: a view, the state or the rig frame is invalid.

    Raised for causes in the request (a client error). A failed invariant of the policy layer or of an
    injected model stays a plain ``ValueError``.
    """


class ObservationKeyError(ObservationError, KeyError):
    """A view or a state entry is missing from the observation.

    Also a ``KeyError``, so lookups that treat a missing optional entry as absent keep working.
    """

    def __str__(self) -> str:
        return Exception.__str__(self)


__all__ = ["ObservationError", "ObservationKeyError"]
