"""Tests for DispatcherClient.

Uses httpx.MockTransport (same approach as dispatcher's own
test_tabby_adapter.py/test_ollama_adapter.py) rather than a live
server -- v0's scope is entirely request-shape / retry-policy /
exception-mapping, which a mock transport covers without needing a
mock HTTP server (matches khonliang-bus-lib's unreachable-URL
precedent, adapted since here the wire behavior itself is under test).
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from dispatcher_lib import (
    AsyncDispatcherClient,
    Busy,
    Cancelled,
    ChatTask,
    DeadlineExceeded,
    DispatcherClient,
    ModelUnavailable,
    StageTimeout,
    TaskInvalid,
)


def _patched_client(handler, **kwargs) -> DispatcherClient:
    client = DispatcherClient("http://test:8790", "test-caller", **kwargs)
    transport = httpx.MockTransport(handler)
    client._http = httpx.Client(transport=transport)
    return client


def _success_envelope(**overrides) -> dict:
    envelope = {
        "job_id": "brk_test",
        "engine": "ollama",
        "engine_instance": "ollama@localhost:11434",
        "queue_wait_ms": 5,
        "engine_ms": 100,
        "total_ms": 105,
        "result": {
            "text": "hi",
            "tokens_in": 3,
            "tokens_out": 1,
            "stop_reason": "stop",
            "raw": {},
        },
    }
    envelope.update(overrides)
    return envelope


def test_construction_requires_base_url_and_caller() -> None:
    with pytest.raises(ValueError):
        DispatcherClient("", "caller")
    with pytest.raises(ValueError):
        DispatcherClient("http://x", "")


def test_run_success_returns_chat_result() -> None:
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured["json"] = json.loads(request.content)
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    result = client.run(
        model="m", task=ChatTask(messages=[{"role": "user", "content": "hi"}]),
    ).result()

    assert result.text == "hi"
    assert result.job_id == "brk_test"
    assert result.tokens_out == 1
    assert captured["json"]["model"] == "m"
    assert captured["json"]["messages"] == [{"role": "user", "content": "hi"}]
    assert captured["json"]["prompt"] is None
    assert captured["json"]["mode"] == "sync"


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def run_submit(request):
    def run(handler, **fields):
        args = {
            "model": "m",
            "task": ChatTask(messages=[{"role": "user", "content": "hi"}]),
            **fields,
        }
        if not request.param:
            with _patched_client(handler) as client:
                return client.run(**args)

        async def submit():
            async with AsyncDispatcherClient("http://test:8790", "test-caller") as client:
                await client._http.aclose()
                client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
                return await client.run(**args)

        return asyncio.run(submit())

    return run


def test_job_fields_reach_dispatcher(run_submit) -> None:
    fields = {
        "priority": 0,
        "est_s": 12.75,
        "select": "vram_free_gb >= 8",
        "order": "-vram_free_gb",
        "run_limit_s": 22.5,
        "logical_job_id": "review-123",
        "allow_offload": False,
        "vram_gb": 8.25,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/submit"
        body = json.loads(request.content)
        assert all(body[key] == value for key, value in fields.items() if key != "vram_gb")
        assert body["allow_offload"] is False
        assert "vram_gb" not in body
        assert body["rusage"] == {"vram_gb": 8.25}
        assert body["queue"] == "batch"
        return httpx.Response(200, json=_success_envelope())

    assert run_submit(handler, queue="batch", **fields).result().text == "hi"


def test_submit_without_job_fields_preserves_wire_bytes(run_submit, monkeypatch) -> None:
    monkeypatch.setattr("dispatcher_lib.client.time", SimpleNamespace(monotonic=lambda: 0.0))

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.content == (
            b'{"model":"m","skill":null,"queue":"default","caller":"test-caller",'
            b'"expected_duration_class":"interactive","timeout_s":60.0,"mode":"sync",'
            b'"metadata":{"role":""},"prompt":null,'
            b'"messages":[{"role":"user","content":"hi"}],"options":{}}'
        )
        return httpx.Response(200, json=_success_envelope())

    assert run_submit(handler).result().text == "hi"


@pytest.mark.parametrize(
    "details",
    [
        {"stage": "queue", "stage_elapsed_ms": {"queue": 2000}},
        {
            "stage": "generation",
            "stage_elapsed_ms": {"queue": 10, "vram": 15, "load": 30, "generation": 2000},
            "stage_limit_s": 2.0,
            "triggered_by": "wall_cap_s",
            "job_id": "brk_test",
        },
        {"triggered_by": "timeout_s"},
    ],
    ids=["queue", "generation", "legacy"],
)
def test_dispatcher_timeout_type_and_details(run_submit, details) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            408,
            json={"error": {"code": "dispatcher.timeout", "message": "expired", "details": details}},
        )

    handle = run_submit(handler)
    with pytest.raises(DeadlineExceeded, match="expired") as caught:
        handle.result()

    error = caught.value
    if "stage" not in details:
        assert type(error) is DeadlineExceeded
    else:
        assert isinstance(error, StageTimeout)
        assert error.stage == details["stage"]
        assert error.stage_elapsed_ms == details["stage_elapsed_ms"]
        assert error.stage_limit_s == details.get("stage_limit_s")
        assert error.triggered_by == details.get("triggered_by")


def test_task_invalid_raises_immediately_no_retry() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            400,
            json={"error": {"code": "dispatcher.bad_request", "message": "bad", "details": {}}},
        )

    client = _patched_client(handler)
    handle = client.run(model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]))
    with pytest.raises(TaskInvalid):
        handle.result()
    assert len(calls) == 1


def test_cancelled_raises_and_does_not_retry() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            409,
            json={"error": {"code": "dispatcher.cancelled", "message": "cancelled", "details": {}}},
        )

    client = _patched_client(handler)
    with pytest.raises(Cancelled):
        client.run(
            model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 1


def test_permanent_unavailable_raises_model_unavailable_no_retry() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            503,
            json={
                "error": {
                    "code": "dispatcher.unavailable",
                    "message": "no engine serves this model",
                    "details": {},
                }
            },
        )

    client = _patched_client(handler)
    with pytest.raises(ModelUnavailable):
        client.run(
            model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 1


def test_post_dispatch_timeout_raises_deadline_exceeded_no_retry() -> None:
    """job_id present -> the engine call was actually made; never
    auto-retry (would risk a double dispatch)."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            408,
            json={
                "error": {
                    "code": "dispatcher.timeout",
                    "message": "engine call exceeded caller_timeout_s",
                    "details": {
                        "job_id": "brk_x", "engine": "ollama",
                        "cancelled_engine_side": False,
                    },
                }
            },
        )

    client = _patched_client(handler)
    with pytest.raises(DeadlineExceeded) as exc_info:
        client.run(
            model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 1
    assert exc_info.value.details["job_id"] == "brk_x"


def test_pre_dispatch_wait_timeout_raises_deadline_exceeded() -> None:
    """No job_id -> pre-dispatch admission wait; still not retried,
    since the caller's own timeout_s already elapsed."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            408,
            json={
                "error": {
                    "code": "dispatcher.timeout",
                    "message": "waited for an engine slot until timeout",
                    "details": {"wait_stage": "engine_slot"},
                }
            },
        )

    client = _patched_client(handler)
    with pytest.raises(DeadlineExceeded):
        client.run(
            model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 1


def test_engine_error_502_raises_deadline_exceeded_no_retry() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            502,
            json={
                "error": {
                    "code": "dispatcher.engine_error",
                    "message": "boom",
                    "details": {"job_id": "brk_y", "engine": "ollama"},
                }
            },
        )

    client = _patched_client(handler)
    with pytest.raises(DeadlineExceeded):
        client.run(
            model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 1


def test_backpressure_retries_then_succeeds() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": "dispatcher.backpressure",
                        "message": "shed",
                        "details": {"retry_after_s": 0.01},
                    }
                },
            )
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    result = client.run(
        model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        deadline_s=5,
    ).result()
    assert len(calls) == 2
    assert result.job_id == "brk_test"


def test_retry_reduces_subsequent_timeout_s() -> None:
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": "dispatcher.backpressure",
                        "message": "shed",
                        "details": {"retry_after_s": 0.05},
                    }
                },
            )
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    client.run(
        model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        deadline_s=2,
    ).result()
    assert bodies[1]["timeout_s"] < bodies[0]["timeout_s"]


def test_deadline_exhausted_waiting_for_retry_raises_busy() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            503,
            json={
                "error": {
                    "code": "dispatcher.queue_full",
                    "message": "full",
                    "details": {"retry_after_s": 30.0},
                }
            },
        )

    client = _patched_client(handler)
    with pytest.raises(Busy):
        client.run(
            model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
            deadline_s=1,
        ).result()
    assert len(calls) == 1


def test_transport_error_retries_then_succeeds() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    result = client.run(
        model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        deadline_s=5,
    ).result()
    assert len(calls) == 2
    assert result.job_id == "brk_test"


def test_run_never_raises_synchronously_errors_are_on_handle() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"code": "dispatcher.bad_request", "message": "bad", "details": {}}},
        )

    client = _patched_client(handler)
    handle = client.run(model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]))
    with pytest.raises(TaskInvalid):
        handle.result()


# ----- fr_dispatcher_94a483f6: skill= support -----


def test_run_with_skill_sends_skill_field_and_no_model() -> None:
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured["json"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=_success_envelope(model="review-hot-tier-model", skill_requested="review_diff"),
        )

    client = _patched_client(handler)
    result = client.run(
        skill="review_diff",
        task=ChatTask(messages=[{"role": "user", "content": "x"}]),
    ).result()

    assert captured["json"]["skill"] == "review_diff"
    assert captured["json"]["model"] is None
    assert result.skill_requested == "review_diff"
    assert result.envelope["model"] == "review-hot-tier-model"


def test_run_with_model_sends_null_skill() -> None:
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured["json"] = json.loads(request.content)
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    result = client.run(
        model="m", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
    ).result()

    assert captured["json"]["model"] == "m"
    assert captured["json"]["skill"] is None
    assert result.skill_requested is None


def test_run_with_neither_model_nor_skill_raises_task_invalid_no_network() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    with pytest.raises(TaskInvalid):
        client.run(
            task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 0


def test_run_with_both_model_and_skill_raises_task_invalid_no_network() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    with pytest.raises(TaskInvalid):
        client.run(
            model="m", skill="review_diff",
            task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 0


def test_run_with_empty_string_model_raises_task_invalid_no_network() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    with pytest.raises(TaskInvalid):
        client.run(
            model="", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 0


def test_run_with_empty_string_skill_raises_task_invalid_no_network() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    with pytest.raises(TaskInvalid):
        client.run(
            skill="", task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 0


def test_run_unknown_skill_maps_to_task_invalid() -> None:
    """Server-side unknown skill is a 400 dispatcher.bad_request --
    the existing retry loop already treats that as non-retryable
    TaskInvalid, no new mapping needed."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": "dispatcher.bad_request",
                    "message": "unknown skill 'no_such_skill'",
                    "details": {},
                }
            },
        )

    client = _patched_client(handler)
    with pytest.raises(TaskInvalid):
        client.run(
            skill="no_such_skill",
            task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()


def test_run_with_non_string_model_raises_task_invalid_no_network() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    with pytest.raises(TaskInvalid):
        client.run(
            model=123, task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 0


def test_run_with_non_string_skill_raises_task_invalid_no_network() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=_success_envelope())

    client = _patched_client(handler)
    with pytest.raises(TaskInvalid):
        client.run(
            skill=123, task=ChatTask(messages=[{"role": "user", "content": "x"}]),
        ).result()
    assert len(calls) == 0
