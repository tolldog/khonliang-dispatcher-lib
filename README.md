# khonliang-dispatcher-lib

Client shim library for `khonliang-dispatcher` (MS-GPU-GATEWAY PR4,
v0). Gives callers a `run(...).result()` call with a single
dispatch and retry budget through queueing, backpressure, and VRAM
admission waits — instead of each caller hand-rolling its own
HTTP-plus-retry loop against `POST /v1/submit`.
The HTTP client has a separate per-operation timeout.

## Install

```sh
pip install git+https://github.com/<org>/khonliang-dispatcher-lib.git
```

## Usage

```python
from dispatcher_lib import DispatcherClient, ChatTask

client = DispatcherClient(base_url="http://localhost:8790", caller="khonliang-reviewer")
result = client.run(
    model="review-hot-tier-model",
    task=ChatTask(messages=[{"role": "user", "content": "..."}]),
    urgency="interactive",
    deadline_s=300,
).result()
print(result.text)
```

Or, if the dispatcher has a `skill_policy.yaml` configured
(fr_dispatcher_94a483f6), ask by skill instead of naming a model
directly — `model`/`skill` are mutually exclusive, exactly one
required:

```python
result = client.run(
    skill="review_diff",
    task=ChatTask(messages=[{"role": "user", "content": "..."}]),
    deadline_s=300,
).result()
print(result.envelope["model"])   # the model the skill resolved to
print(result.skill_requested)     # "review_diff"
```

`result()` raises a typed `DispatcherError` rather than an HTTP
status code. See `dispatcher_lib.exceptions` for the failure types,
including `AmbiguousOutcome` when a request may have run but no
response arrived. Do not automatically resubmit in that case.

## v0 scope

Blocking-only: no background thread, status-stream callback, or
deferred `submit()`/`result(job_id)`. The client retries connection
failures and retryable server responses that confirm the engine was
not called. It does not retry after a transport failure that may have
occurred after sending the request.

Each `run()` generates its own `metadata.idempotency_key` and reuses
it for safe retries. The dispatcher claims that key only after
admission; a replay can race the original request and dispatch twice
if it arrives before the claim. A cached outcome can also expire.
The key is available in `AmbiguousOutcome.details` for correlation,
not as a guarantee that replay is safe.

## What belongs here / what doesn't

Same boundary as the other `khonliang-*-lib` sibling repos: this
package is the wire-contract client only. Skill-specific logic
(what model to ask for, how to shape a review-diff prompt) belongs in
the calling agent's own repo, not here.
