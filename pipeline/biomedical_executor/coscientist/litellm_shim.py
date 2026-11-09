"""Make the hypothesis generator work with reasoning models, without editing the onko_loop repo.

the `LiteLLMLLM.generate` calls `litellm.completion(...)` without `stream=True`. That
is fine for a model that answers immediately. A reasoning model is not: Kimi K3 thinks for a
long time before emitting anything, OpenRouter keeps the connection alive with whitespace
while it does, and litellm's non-streaming client tries to parse that padding as JSON:

    OpenrouterException - Unable to get json response -
    Expecting value: line 379 column 1 (char 2079)
    Original Response: <~200 blank lines>

The agent never ran. Nothing was wrong with K3 or with the onko_loop code — our own agents call
OpenRouter through the OpenAI SDK directly and K3 works there fine. It is specifically
litellm's non-streaming JSON path that cannot cope with keep-alive padding.

The fix is to stream and reassemble. An SSE parser is built to skip keep-alive frames, so the
padding that broke the buffered path is simply consumed. `litellm.stream_chunk_builder` is
litellm's own helper for rebuilding a normal `ModelResponse` from chunks, so callers see
exactly what they saw before.

**Why a monkeypatch rather than a patch to her file.** The onko_loop repo is import-as-library and
unedited by contract — that is what lets both codebases move independently. Her `generate()`
does `from litellm import completion` *inside* the method, so the attribute is resolved per
call and patching the module reaches her without touching her source.

Deliberately conservative: an explicit `stream=True` caller is passed through untouched, and
any failure during reassembly falls back to the original buffered call rather than
substituting something different. If this shim ever makes things worse, it gets out of the way.
"""
from __future__ import annotations

from typing import Any

_installed = False
_real_completion = None


def install(log=None) -> bool:
    """Patch `litellm.completion` to stream and reassemble. Idempotent; returns True if active."""
    global _installed, _real_completion
    _log = log or (lambda m: None)
    if _installed:
        return True
    try:
        import litellm
    except ImportError:
        _log("litellm not installed — shim not applied")
        return False

    _real_completion = litellm.completion
    import os
    import threading

    def _deadline(kwargs) -> float:
        # Keep-alive padding resets the socket read timeout, so a stalled upstream never times
        # out on its own. Cap the whole call on the wall clock instead.
        return float(os.environ.get("ONKO_LLM_DEADLINE")
                     or max(300.0, 2 * float(kwargs.get("timeout") or 180)))

    def _with_deadline(fn, secs: float):
        box: dict = {}

        def run():
            try:
                box["ok"] = fn()
            except BaseException as e:      # handed back to the caller below
                box["err"] = e
        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(secs)
        if t.is_alive():
            raise TimeoutError(f"LLM call exceeded {secs:.0f}s wall clock")
        if "err" in box:
            raise box["err"]
        return box["ok"]

    def _streamed_completion(*args: Any, **kwargs: Any):
        # Respect an explicit choice; only the buffered path is broken.
        if kwargs.get("stream"):
            return _real_completion(*args, **kwargs)
        secs = _deadline(kwargs)
        try:
            chunks = _with_deadline(
                lambda: list(_real_completion(*args, **{**kwargs, "stream": True})), secs)
            rebuilt = litellm.stream_chunk_builder(chunks, messages=kwargs.get("messages"))
            # `rebuilt is not None` is not enough: for some providers (Claude via Argo)
            # it rebuilds fine but the content is silently empty. Check content too.
            content = None
            if rebuilt is not None:
                try:
                    content = rebuilt.choices[0].message.content
                except Exception:
                    content = None
            if content:
                return rebuilt
            _log("stream reassembly produced no content, falling back to the buffered call")
        except Exception as e:
            _log(f"streaming failed ({type(e).__name__}); falling back to the buffered call")
        return _with_deadline(lambda: _real_completion(*args, **kwargs), secs)

    litellm.completion = _streamed_completion
    _installed = True
    _log("litellm shim installed: completions now stream and reassemble "
         "(reasoning models emit keep-alive padding the buffered parser cannot read)")
    return True


def uninstall() -> None:
    global _installed
    if _installed and _real_completion is not None:
        import litellm
        litellm.completion = _real_completion
        _installed = False


def installed() -> bool:
    return _installed
