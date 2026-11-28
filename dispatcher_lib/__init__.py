"""khonliang-dispatcher-lib: client shim for khonliang-dispatcher.

v0 (blocking-only)::

    from dispatcher_lib import DispatcherClient, ChatTask

    client = DispatcherClient(base_url="http://localhost:8790", caller="khonliang-reviewer")
    result = client.run(
        model="review-hot-tier-model",
        task=ChatTask(messages=[{"role": "user", "content": "..."}]),
        urgency="interactive",
        deadline_s=300,
    ).result()
    print(result.text)

See the typed exceptions in ``dispatcher_lib.exceptions`` for the
failure modes ``result()`` can raise.
"""

from __future__ import annotations

from dispatcher_lib.client import ChatResult, DispatcherClient, Handle
from dispatcher_lib.exceptions import (
    AmbiguousOutcome,
    Busy,
    Cancelled,
    DeadlineExceeded,
    DispatcherError,
    ModelUnavailable,
    TaskInvalid,
)
from dispatcher_lib.tasks import ChatTask, PromptTask, Task

__version__ = "0.1.0"

__all__ = [
    "DispatcherClient",
    "Handle",
    "ChatResult",
    "ChatTask",
    "PromptTask",
    "Task",
    "DispatcherError",
    "AmbiguousOutcome",
    "Busy",
    "DeadlineExceeded",
    "ModelUnavailable",
    "TaskInvalid",
    "Cancelled",
    "__version__",
]
