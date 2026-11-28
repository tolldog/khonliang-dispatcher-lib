"""Synchronous client for khonliang-dispatcher's POST /v1/submit.

Gives callers a run(...).result() call that holds a single caller
deadline through pre-dispatch queueing/backpressure/VRAM-wait,
retrying only connect failures and server-confirmed pre-dispatch
failures. A transport failure after the request may have been sent
is surfaced without replay: the server's idempotency claim starts at
admission, not receipt. The client is blocking-only; it does not
submit jobs in the background or poll for results.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Optional
from uuid import uuid4

import httpx

from dispatcher_lib.exceptions import (
    AmbiguousOutcome,
    Busy,
    Cancelled,
    DeadlineExceeded,
    DispatcherError,
    ModelUnavailable,
    TaskInvalid,
)
from dispatcher_lib.tasks import Task, task_to_submit_fields

logger = logging.getLogger(__name__)

# Error codes whose envelope never carries job_id/engine -- the engine
# was never called, so a retry can't double-dispatch. Codes not in
# this set are treated as post-dispatch (ambiguous) or non-retryable.
_PRE_DISPATCH_RETRYABLE_CODES = frozenset(
    {
        "dispatcher.unavailable",
        "dispatcher.vram_safety",
        "dispatcher.backpressure",
        "dispatcher.queue_full",
    }
)

# Minimum per-attempt timeout_s sent to the server. Below this, a
# retry is more likely to burn the whole remaining deadline just
# waiting than to get useful engine time -- treat it as exhausted.
_MIN_ATTEMPT_TIMEOUT_S = 0.5

# Backoff used for a connection-level failure (dispatcher unreachable)
# where the server has no retry_after_s to offer -- the request never
# left the client, so retrying is always safe.
_CONNECT_RETRY_BACKOFF_S = 1.0


@dataclass
class ChatResult:
    """Normalized success result -- mirrors SPEC.md's outcome
    envelope's "result" block, plus the fields a caller typically
    wants to log (job_id, timing)."""

    text: str
    tokens_in: Optional[int]
    tokens_out: Optional[int]
    stop_reason: Optional[str]
    raw: Any
    job_id: str
    engine: str
    engine_instance: str
    queue_wait_ms: int
    engine_ms: int
    total_ms: int
    envelope: dict[str, Any]
    # fr_dispatcher_94a483f6 (dispatcher-side): the skill= the caller
    # submitted, if it used the resolver; None for an ordinary
    # model=-based call. `model` above always reports the resolved
    # value regardless of which field was used.
    skill_requested: Optional[str] = None


class Handle:
    """Returned by DispatcherClient.run(...). v0 has already run the
    full submit-and-retry loop by construction time -- result() just
    returns the outcome or re-raises the stored exception. Kept as a
    distinct object (rather than returning ChatResult directly) so
    call sites don't need to change when a deferred mode lands and
    result() starts actually blocking on network activity."""

    def __init__(
        self,
        *,
        outcome: Optional[ChatResult] = None,
        error: Optional[DispatcherError] = None,
    ) -> None:
        if (outcome is None) == (error is None):
            raise ValueError("Handle needs exactly one of outcome or error")
        self._outcome = outcome
        self._error = error

    def result(self) -> ChatResult:
        if self._error is not None:
            raise self._error
        assert self._outcome is not None
        return self._outcome


class DispatcherClient:
    """Sync HTTP client for khonliang-dispatcher's /v1/submit."""

    def __init__(
        self,
        base_url: str,
        caller: str,
        *,
        timeout: float = 30.0,
    ) -> None:
        if not base_url or not caller:
            raise ValueError("base_url and caller required")
        self.base_url = base_url.rstrip("/")
        self.caller = caller
        self._http = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "DispatcherClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def run(
        self,
        *,
        model: Optional[str] = None,
        skill: Optional[str] = None,
        task: Task,
        urgency: str = "interactive",
        deadline_s: float = 60.0,
        queue: str = "default",
        role: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> Handle:
        """Submit a task with ``deadline_s`` for dispatch and retries.
        The HTTP client has a separate per-operation timeout.
        Typed failures are captured on the returned Handle so
        ``result()`` is the single place callers need to guard.

        The client owns ``metadata.idempotency_key``: it generates a
        fresh key for each run and reuses it across safe retries.

        ``model``/``skill`` are a mutually-exclusive one-of, mirroring
        the dispatcher's own ``parse_model_or_skill`` contract
        (fr_dispatcher_94a483f6): exactly one is required. Rejected
        client-side, before any network call, as ``TaskInvalid`` when
        both or neither are given, or when either is present but an
        empty string (an explicit ``None`` on the unused side is NOT
        an error -- same one-of convention the dispatcher itself uses
        for prompt/messages and model/skill)."""
        try:
            _validate_model_or_skill(model, skill)
            outcome = self._run_with_retry(
                model=model, skill=skill, task=task, urgency=urgency,
                deadline_s=deadline_s, queue=queue, role=role,
                metadata=metadata or {},
            )
            return Handle(outcome=outcome)
        except DispatcherError as exc:
            return Handle(error=exc)

    # ----- internals -----

    def _run_with_retry(
        self, *, model: Optional[str], skill: Optional[str], task: Task,
        urgency: str, deadline_s: float, queue: str, role: str,
        metadata: dict[str, Any],
    ) -> ChatResult:
        start = time.monotonic()
        submit_metadata = {"role": role, **metadata, "idempotency_key": uuid4().hex}
        while True:
            remaining = deadline_s - (time.monotonic() - start)
            if remaining < _MIN_ATTEMPT_TIMEOUT_S:
                raise DeadlineExceeded(
                    f"deadline_s={deadline_s} exhausted before a "
                    "dispatch attempt could complete"
                )

            body = {
                "model": model,
                "skill": skill,
                "queue": queue,
                "caller": self.caller,
                "expected_duration_class": urgency,
                "timeout_s": remaining,
                "mode": "sync",
                "metadata": submit_metadata,
                **task_to_submit_fields(task),
            }

            try:
                resp = self._http.post(f"{self.base_url}/v1/submit", json=body)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                # The HTTP request could not have been sent.
                remaining = deadline_s - (time.monotonic() - start)
                if remaining - _CONNECT_RETRY_BACKOFF_S < _MIN_ATTEMPT_TIMEOUT_S:
                    raise DeadlineExceeded(
                        f"dispatcher unreachable within deadline_s={deadline_s}: {exc}"
                    ) from exc
                logger.warning("dispatcher unreachable, will retry: %s", exc)
                time.sleep(_CONNECT_RETRY_BACKOFF_S)
                continue
            except httpx.PoolTimeout as exc:
                raise DeadlineExceeded(
                    "could not acquire a dispatcher connection"
                ) from exc
            except httpx.TransportError as exc:
                # Do not replay: the server may still be admitting the
                # original request and not yet have claimed its key.
                raise AmbiguousOutcome(
                    f"dispatcher did not return a response; the request may have run: {exc}",
                    details={"idempotency_key": submit_metadata["idempotency_key"]},
                ) from exc

            if resp.status_code == 200:
                return _result_from_envelope(resp.json())

            # A server-confirmed pre-dispatch failure can wait and retry.
            self._handle_error_response(
                resp, remaining_s=deadline_s - (time.monotonic() - start),
            )

    def _handle_error_response(self, resp: httpx.Response, *, remaining_s: float) -> None:
        try:
            envelope = resp.json()
            error = envelope.get("error", {})
        except ValueError:
            error = {}
        code = error.get("code", "")
        message = error.get("message", resp.text)
        details = error.get("details", {})

        if resp.status_code == 400:
            raise TaskInvalid(message, details=details)

        if resp.status_code == 409:
            raise Cancelled(message, details=details)

        # Post-dispatch: the engine was actually called (job_id/engine
        # present) -- never auto-retry, the caller must decide.
        if "job_id" in details or "engine" in details:
            raise DeadlineExceeded(message, details=details)

        if code not in _PRE_DISPATCH_RETRYABLE_CODES:
            # Covers dispatcher.timeout from a pre-dispatch admission
            # wait (DispatchWaitTimeoutError -- no job_id, but the
            # caller's own timeout_s already elapsed waiting for an
            # engine slot or VRAM, so there's no budget left to retry
            # into) plus any other 4xx/5xx we don't recognize -- be
            # conservative and surface those rather than silently
            # retrying an unknown failure mode.
            raise DeadlineExceeded(message, details=details)

        retry_after_s = details.get("retry_after_s")
        if retry_after_s is None:
            # match() determined the mismatch is permanent -- retrying
            # forever is the exact bug this omission exists to prevent.
            raise ModelUnavailable(message, details=details)

        # Sleep the full predicted interval (informed retry, per the
        # milestone doc) rather than a clamped partial wait -- a
        # partial sleep just burns budget without giving the next
        # attempt a real shot, so fail fast instead if the hint alone
        # would exhaust (or nearly exhaust) the remaining deadline.
        retry_after_s = float(retry_after_s)
        if retry_after_s <= 0 or remaining_s - retry_after_s < _MIN_ATTEMPT_TIMEOUT_S:
            raise Busy(
                f"retryable ({code}) but deadline would be exhausted "
                f"waiting retry_after_s={retry_after_s}",
                details=details,
            )
        time.sleep(retry_after_s)


def _result_from_envelope(envelope: dict[str, Any]) -> ChatResult:
    result = envelope.get("result", {})
    return ChatResult(
        text=result.get("text", ""),
        tokens_in=result.get("tokens_in"),
        tokens_out=result.get("tokens_out"),
        stop_reason=result.get("stop_reason"),
        raw=result.get("raw"),
        job_id=envelope.get("job_id", ""),
        engine=envelope.get("engine", ""),
        engine_instance=envelope.get("engine_instance", ""),
        queue_wait_ms=envelope.get("queue_wait_ms", 0),
        engine_ms=envelope.get("engine_ms", 0),
        total_ms=envelope.get("total_ms", 0),
        envelope=envelope,
        # fr_dispatcher_94a483f6: top-level on the dispatcher's own
        # envelope (not nested under "intent") specifically so it
        # survives a later GET /v1/jobs/<id> lookup -- see the
        # dispatcher repo's envelopes.py for why.
        skill_requested=envelope.get("skill_requested"),
    )


def _validate_model_or_skill(model: Any, skill: Any) -> None:
    """Client-side mirror of the dispatcher's own
    ``parse_model_or_skill`` one-of validation -- fails fast before
    any network call rather than round-tripping an obviously-malformed
    request. An explicit ``None`` on the unused side alongside a real
    value on the other is fine (matches the dispatcher's own
    prompt/messages and model/skill one-of convention); only a
    non-string type, an explicit empty string, or both/neither
    present, is rejected.

    Typed ``Any`` (not ``Optional[str]``) deliberately -- Python type
    hints aren't enforced at runtime, and a caller passing
    ``skill=123`` needs the SAME fast-fail-before-network treatment
    as any other malformed input (codex review finding: the type
    check was missing even though the docstring already claimed to
    mirror the dispatcher's validation, which does check type)."""
    if model is not None and not isinstance(model, str):
        raise TaskInvalid(
            f"model must be a string; got {type(model).__name__}"
        )
    if skill is not None and not isinstance(skill, str):
        raise TaskInvalid(
            f"skill must be a string; got {type(skill).__name__}"
        )
    if model == "":
        raise TaskInvalid("model must be a non-empty string if present")
    if skill == "":
        raise TaskInvalid("skill must be a non-empty string if present")
    if model is None and skill is None:
        raise TaskInvalid("must provide either model or skill")
    if model is not None and skill is not None:
        raise TaskInvalid(
            "must provide either model or skill, not both -- they "
            "are mutually exclusive"
        )
