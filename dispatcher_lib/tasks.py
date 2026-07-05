"""Task shapes accepted by DispatcherClient.run(...).

Mirrors SPEC.md's POST /v1/submit request envelope's prompt/messages
task fields -- kept as a thin dataclass rather than a raw dict so
callers get IDE completion and the client can validate shape before
ever hitting the wire (TaskInvalid should be rare, not the caller's
first signal that they built the request wrong).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ChatTask:
    """Chat-shaped request: a list of {"role", "content"} messages."""

    messages: list[dict[str, str]]
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("ChatTask.messages must be non-empty")


@dataclass
class PromptTask:
    """Bare-prompt request, for engines/skills that don't need chat
    structure."""

    prompt: str
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.prompt:
            raise ValueError("PromptTask.prompt must be non-empty")


Task = ChatTask | PromptTask


def task_to_submit_fields(task: Task) -> dict[str, Any]:
    """Map a Task onto POST /v1/submit's prompt/messages/options
    fields (SPEC.md's request envelope: "one of" prompt or messages)."""
    if isinstance(task, ChatTask):
        return {"prompt": None, "messages": task.messages, "options": task.options}
    if isinstance(task, PromptTask):
        return {"prompt": task.prompt, "messages": None, "options": task.options}
    raise TypeError(f"unsupported task type: {type(task).__name__}")
