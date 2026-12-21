"""Refuse repeated model queries over one unchanged episode revision."""

from __future__ import annotations

import contextlib
import contextvars
import json
from collections.abc import Iterator
from dataclasses import dataclass, field

import a11
from pydantic import BaseModel

from agent import engine


@dataclass
class QueryGuard:
    """Successful query signatures seen at the current episode revision."""

    episode_id: str = ""
    revision: int = -1
    signatures: set[tuple[str, str]] = field(default_factory=set)

    def claim(self, name: str, request: BaseModel) -> tuple[str, str]:
        """Claim one request or refuse its repeated signature."""
        episode_id = str(getattr(request, "episode_id"))
        state = engine.load_state(episode_id)
        if (episode_id, state.revision) != (self.episode_id, self.revision):
            self.episode_id = episode_id
            self.revision = state.revision
            self.signatures.clear()
        signature = (
            name,
            json.dumps(
                request.model_dump(mode="json"), sort_keys=True, separators=(",", ":"),
            ),
        )
        if signature in self.signatures:
            raise a11.Status(
                code=a11.StatusCode.FAILED_PRECONDITION,
                message=(
                    f"the same {name} request already ran and nothing has changed since;"
                    " reuse its result, or change the request"
                ),
            ).to_exception()
        self.signatures.add(signature)
        return signature

    def release(self, signature: tuple[str, str]) -> None:
        """Forget a request whose query failed before producing a result."""
        self.signatures.discard(signature)


_ACTIVE: contextvars.ContextVar[QueryGuard | None] = contextvars.ContextVar(
    "agent_query_guard", default=None
)


@contextlib.contextmanager
def reject_repeats() -> Iterator[None]:
    """Guard queries launched by the current model-driven play."""
    token = _ACTIVE.set(QueryGuard())
    try:
        yield
    finally:
        _ACTIVE.reset(token)


@contextlib.contextmanager
def once(name: str, request: BaseModel) -> Iterator[None]:
    """Refuse an identical successful query at the current revision."""
    guard = _ACTIVE.get()
    if guard is None:
        yield
        return
    signature = guard.claim(name, request)
    try:
        yield
    except BaseException:
        guard.release(signature)
        raise
