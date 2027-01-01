"""Typed failures for DispatcherClient.run(...).result().

Callers branch on exception type instead of parsing HTTP status codes
or error envelope shapes themselves -- the whole point of the shim is
that clients stay ignorant of the wire contract.
"""

from __future__ import annotations

from typing import Any, Optional


class DispatcherError(Exception):
    """Base class for all typed failures raised by DispatcherClient."""

    def __init__(self, message: str, *, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.details = details or {}


class Busy(DispatcherError):
    """Retries were exhausted within the caller's deadline on a
    retryable pre-dispatch failure (queue full, backpressure shed,
    VRAM admission wait, engine unavailable with a retry hint). The
    engine was never called for the attempt that raised this -- a
    fresh call with a new deadline is always safe."""


class DeadlineExceeded(DispatcherError):
    """Either a post-dispatch failure occurred (the engine call was
    actually made and may still be running server-side -- retrying
    risks a double dispatch, so this is raised instead of retried),
    or pre-dispatch retries ran out the caller's deadline. Check
    ``details.get("cancelled_engine_side")`` and
    ``details.get("job_id")`` to tell the two cases apart."""


class StageTimeout(DeadlineExceeded):
    """The dispatcher reported which stage exceeded its wall-clock cap."""

    def __init__(self, message: str, *, details: dict[str, Any]) -> None:
        super().__init__(message, details=details)
        self.stage: str = details["stage"]
        self.stage_elapsed_ms: dict[str, int] = details.get("stage_elapsed_ms", {})
        self.stage_limit_s: float | None = details.get("stage_limit_s")
        self.triggered_by: str | None = details.get("triggered_by")


class ModelUnavailable(DispatcherError):
    """The dispatcher determined the mismatch is permanent (no engine
    serves this model, or a routing/requirements fence rejected every
    candidate for a reason that can never clear). Never retried --
    matches the server's own retry_after_s-omitted convention for
    permanent EngineUnavailableError causes."""


class TaskInvalid(DispatcherError):
    """The request itself was malformed (400 bad_request). Never
    retried -- retrying an invalid request just fails the same way
    again."""


class Cancelled(DispatcherError):
    """Another caller's DELETE /v1/logical_jobs/<id> cancelled this
    request while it was still queued for an engine slot (409
    dispatcher.cancelled). Distinct from Busy: this wasn't shed for
    capacity, it was explicitly killed -- silently retrying would
    ignore that decision."""
