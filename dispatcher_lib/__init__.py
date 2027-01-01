"""khonliang-dispatcher-lib: client shim for khonliang-dispatcher.

Synchronous usage::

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

from dispatcher_lib.client import AsyncDispatcherClient, ChatResult, DispatcherClient, Handle
from dispatcher_lib.exceptions import (
    Busy,
    Cancelled,
    DeadlineExceeded,
    DispatcherError,
    ModelUnavailable,
    StageTimeout,
    TaskInvalid,
)
from dispatcher_lib.tasks import ChatTask, PromptTask, Task

__version__ = "0.2.0"

__all__ = [
    "DispatcherClient",
    "AsyncDispatcherClient",
    "Handle",
    "ChatResult",
    "ChatTask",
    "PromptTask",
    "Task",
    "DispatcherError",
    "Busy",
    "DeadlineExceeded",
    "StageTimeout",
    "ModelUnavailable",
    "TaskInvalid",
    "Cancelled",
    "__version__",
]
