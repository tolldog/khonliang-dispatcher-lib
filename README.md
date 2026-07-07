# khonliang-dispatcher-lib

Client shim library for `khonliang-dispatcher` (MS-GPU-GATEWAY PR4,
v0). Gives callers a `run(...).result()` call that holds a single
caller-supplied deadline through queueing, backpressure, and VRAM
admission waits — instead of each caller hand-rolling its own
HTTP-plus-retry loop against `POST /v1/submit`.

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

`result()` raises one of `Busy`, `DeadlineExceeded`, `ModelUnavailable`,
`TaskInvalid`, or `Cancelled` (see `dispatcher_lib.exceptions`) instead
of an HTTP status code — callers branch on failure *kind*, not on
parsing the dispatcher's wire contract themselves.

## v0 scope

Blocking-only: no background thread, no status-stream callback, no
deferred `submit()`/`result(job_id)`. Retries are informed —
only failures the dispatcher's own error envelope marks as
pre-dispatch (the engine adapter was never called) are retried
automatically; anything that reached the engine is surfaced to the
caller rather than silently retried, since a retry there could
double-dispatch. See the dispatcher repo's
`docs/MS-GPU-GATEWAY-DRAFT.md` for the full milestone context, and its
PR4 plan for why deferred mode / idempotency keys are out of scope
for v0 (they need a companion dispatcher-side change that doesn't
exist yet).

## What belongs here / what doesn't

Same boundary as the other `khonliang-*-lib` sibling repos: this
package is the wire-contract client only. Skill-specific logic
(what model to ask for, how to shape a review-diff prompt) belongs in
the calling agent's own repo, not here.
