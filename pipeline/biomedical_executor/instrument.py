"""The seam between the LLM client and whatever is timing it.

The timing tree (`coscientist/artifacts.Timer`) needs per-stage LLM call and token counts.
The obvious way to get them — have every agent report its own usage — is the way that fails:
one forgotten call site and the stage looks free, and you cannot tell a cheap stage from an
un-instrumented one. So the *client* reports, once, at the only place a request is actually
made, and whichever span is active picks it up.

This module holds nothing but that rendezvous point. It lives above both `loop/` and
`coscientist/` and imports neither, so the client does not have to know the timer exists and
the timer does not have to know the client does. With no timer running, recording is a no-op
— `loop/llm.py` stays usable on its own, which is how most of the existing tests call it.

Stdlib only, deliberately: it is imported on every LLM call.
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

#: The span currently accumulating counters. A `contextvar` rather than a global because
#: hypotheses may be processed concurrently, and counters landing on the wrong hypothesis
#: are worse than no counters — they read as real.
_ACTIVE: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "bioexec_active_span", default=None)


def set_active(span: Optional[Any]) -> contextvars.Token:
    """Make `span` the recipient of subsequent counter updates. Returns a reset token."""
    return _ACTIVE.set(span)


def reset_active(token: contextvars.Token) -> None:
    _ACTIVE.reset(token)


def active() -> Optional[Any]:
    return _ACTIVE.get()


def _target_span() -> Optional[Any]:
    """Which span should receive a counter update.

    The installed run timer wins over the contextvar when there is one. That looks redundant
    until you follow an Academy agent: `manager.launch()` creates an asyncio task, and a task
    captures its context AT CREATION — before the coder's span is opened. Its LLM calls
    therefore carry a stale `_ACTIVE` and land on whichever span was open at launch, which
    is the parent. Asking the timer for the span that is open RIGHT NOW attributes the call
    to the sub-agent actually making it, which is the whole point of the sub-agent rows.

    The contextvar remains the fallback for direct use with no timer installed (tests, and
    `loop/` used on its own). The stack-based answer assumes the pipeline processes one thing
    at a time, which it does — §2b routes hypotheses through the spine one at a time.
    """
    timing = _TIMING.get()
    if timing is not None:
        current = getattr(timing, "active", None)
        if current is not None:
            return current
    return _ACTIVE.get()


def record_llm_call(*, model: str = "", prompt_tokens: int = 0, completion_tokens: int = 0,
                    attempts: int = 1, failed: bool = False) -> None:
    """Attribute one completed LLM request to the active span, if any.

    Never raises: instrumentation that can break a run is worse than instrumentation that is
    occasionally missing. A malformed usage payload costs a counter, not the pipeline.
    """
    span = _target_span()
    if span is None:
        return
    recorder: Optional[Callable[..., None]] = getattr(span, "add_llm_call", None)
    if recorder is None:
        return
    try:
        recorder(model=model, prompt_tokens=prompt_tokens,
                 completion_tokens=completion_tokens, attempts=attempts, failed=failed)
    except Exception:
        pass


#: The run-level timing tree, installed by the entrypoint. Orchestrators reach it through
#: `timed()` below rather than being handed a `RunDir`, so a 700-line module that already
#: builds its own artifacts does not have to be re-plumbed to become measurable.
_TIMING: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "bioexec_timing", default=None)


def set_timing(timing: Optional[Any]) -> contextvars.Token:
    return _TIMING.set(timing)


def reset_timing(token: contextvars.Token) -> None:
    _TIMING.reset(token)


def current_timing() -> Optional[Any]:
    return _TIMING.get()


@contextmanager
def timed(name: str, *, hyp: Optional[int] = None, queue: bool = False) -> Iterator[Any]:
    """Time a stage against the installed run timer — a NO-OP when none is installed.

    That no-op is the reason this is safe to sprinkle through existing orchestrators: every
    current caller and test runs with no timer installed and is completely unaffected, while
    a run started through the entrypoint gets the full breakdown.
    """
    timing = _TIMING.get()
    if timing is None:
        yield None
        return
    with timing.timed(name, hyp=hyp, queue=queue) as span:
        yield span


def note(key: str, value: Any) -> None:
    """Attach a free-form note to the active span (e.g. 'galaxy_jobs': 3)."""
    span = _target_span()
    if span is None:
        return
    setter = getattr(span, "add_note", None)
    if setter is None:
        return
    try:
        setter(key, value)
    except Exception:
        pass
