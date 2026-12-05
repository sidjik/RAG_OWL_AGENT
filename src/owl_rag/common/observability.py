"""Optional Langfuse SDK spans; credentials and hidden reasoning are never traced."""

import os
from contextlib import contextmanager
from functools import lru_cache

from langfuse import Langfuse


@lru_cache(maxsize=1)
def tracing_client() -> Langfuse | None:
    if os.getenv("LANGFUSE_TRACING_ENABLED", "false").lower() != "true":
        return None
    if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
        raise ValueError("Enabled tracing requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
    return Langfuse(
        base_url=os.getenv("LANGFUSE_BASE_URL", "http://localhost:3001"),
        environment=os.getenv("LANGFUSE_TRACING_ENVIRONMENT", "local"),
        timeout=5,
    )


def trace_content(value):
    """Recording questions, passages and answers is an explicit local configuration choice."""
    return value if os.getenv("LANGFUSE_CAPTURE_CONTENT", "false").lower() == "true" else None


@contextmanager
def observation(name: str, *, as_type="span", **kwargs):
    client = tracing_client()
    if client is None:
        yield None
        return
    failure = None
    # SDK exception events include exception text. Record only its class instead:
    # upstream error strings can contain request details or credentials.
    with client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as span:
        try:
            yield span
        except BaseException as exc:

            def error_types(error: BaseException) -> set[str]:
                if isinstance(error, BaseExceptionGroup):
                    return {name for child in error.exceptions for name in error_types(child)}
                return {type(error).__name__}

            span.update(level="ERROR", status_message=", ".join(sorted(error_types(exc))))
            failure = exc
    if failure is not None:
        raise failure


def shutdown_tracing() -> None:
    client = tracing_client()
    if client:
        client.shutdown()
