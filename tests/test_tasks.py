from __future__ import annotations

import pytest

from dispatcher_lib.tasks import ChatTask, PromptTask, task_to_submit_fields


def test_chat_task_requires_messages() -> None:
    with pytest.raises(ValueError):
        ChatTask(messages=[])


def test_prompt_task_requires_prompt() -> None:
    with pytest.raises(ValueError):
        PromptTask(prompt="")


def test_task_to_submit_fields_chat() -> None:
    fields = task_to_submit_fields(ChatTask(messages=[{"role": "user", "content": "x"}]))
    assert fields["messages"] == [{"role": "user", "content": "x"}]
    assert fields["prompt"] is None


def test_task_to_submit_fields_prompt() -> None:
    fields = task_to_submit_fields(PromptTask(prompt="why?"))
    assert fields["prompt"] == "why?"
    assert fields["messages"] is None
