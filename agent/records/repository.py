"""Serialise access to durable episode records.

`EpisodeRepository` is the only owner of episode file locking. State models still
encode their transitional version-one disk shape; callers use this repository so
one load-mutate-save cycle cannot overwrite another.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import a11
from filelock import FileLock, Timeout

from agent.mapping import nav
from agent import state as state_models
from agent.state import EpisodeState, EpisodeStatus, NavStateDoc

Result = TypeVar("Result")


@dataclass(frozen=True)
class EpisodeSnapshot:
    """One coherent durable state; `view` projects its navigation view on demand."""

    episode_id: str
    state: EpisodeState

    @property
    def revision(self) -> int:
        return self.state.revision

    @property
    def view(self) -> NavStateDoc:
        return self.state.view()


@dataclass(frozen=True)
class StateDelta:
    """Top-level state sections changed by one commit."""

    fields: tuple[str, ...]


@dataclass(frozen=True)
class Commit:
    """The result and coherent snapshot produced by one transaction."""

    result: object
    snapshot: EpisodeSnapshot
    previous_revision: int
    revision: int
    delta: StateDelta


class EpisodeRepository:
    """Read and write episodes under one data root."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root
        self._locks: dict[Path, FileLock] = {}
        self._mutation_locks: dict[str, threading.RLock] = {}
        self._conditions: dict[str, threading.Condition] = {}

    def episode_dir(self, episode_id: str) -> Path:
        """The directory for `episode_id`."""
        root = self.root if self.root is not None else state_models.EPISODES_DIR
        return root / episode_id

    def _lock(self, episode_id: str) -> FileLock:
        path = self.episode_dir(episode_id) / ".state.lock"
        return self._locks.setdefault(path, FileLock(path))

    @contextmanager
    def mutating(self, episode_id: str) -> Iterator[None]:
        """Serialize writers without preventing subscribers from reading snapshots."""
        lock = self._mutation_locks.setdefault(episode_id, threading.RLock())
        with lock:
            yield

    def exists(self, episode_id: str) -> bool:
        """Whether an episode has a durable state record."""
        return (self.episode_dir(episode_id) / "dashboard" / "state.json").exists()

    @contextmanager
    def locked(self, episode_id: str) -> Iterator[Path]:
        """Hold the inter-process lock for one episode."""
        with self._lock(episode_id):
            yield self.episode_dir(episode_id)

    def read_state(self, episode_id: str) -> EpisodeState:
        """Read one atomic state snapshot."""
        with self.locked(episode_id) as path:
            return EpisodeState.load(path)

    def read(self, episode_id: str) -> EpisodeSnapshot:
        """Read one coherent state and navigation projection."""
        with self.locked(episode_id) as path:
            return EpisodeSnapshot(episode_id, EpisodeState.load(path))

    def write_state(self, episode_id: str, state: EpisodeState) -> None:
        """Write a state snapshot."""
        with self.locked(episode_id) as path:
            nav.assign_object_handles(state)
            state.save(path)

    def create(self, episode_id: str, state: EpisodeState) -> EpisodeSnapshot:
        """Create or replace one episode at revision zero."""
        state = state.model_copy(deep=True)
        state.revision = 0
        self.write_state(episode_id, state)
        self._notify(episode_id)
        return EpisodeSnapshot(episode_id, state)

    def update(
        self,
        episode_id: str,
        change: Callable[[EpisodeState], Result],
        *,
        revise: bool = True,
    ) -> Commit:
        """Apply `change`, increment the revision, and save one coherent commit.

        With ``revise`` false the commit keeps the revision. Bookkeeping that changes no
        agent-visible fact, such as model call counts, uses it so a pending rank stays current.
        """
        with self.mutating(episode_id):
            with self.locked(episode_id) as path:
                state = EpisodeState.load(path)
                before = state.to_dict()
                previous = state.revision
                logged = len(state.graph.log)
                result = change(state)
                state.revision = previous + int(revise)
                _stamp(state, logged)
                nav.assign_object_handles(state)
                state.save(path)
                after = state.to_dict()
                delta = StateDelta(tuple(key for key in after if before.get(key) != after.get(key)))
                commit = Commit(
                    result=result,
                    snapshot=EpisodeSnapshot(episode_id, state.model_copy(deep=True)),
                    previous_revision=previous,
                    revision=state.revision,
                    delta=delta,
                )
        self._notify(episode_id)
        return commit

    def publish_state(self, episode_id: str, state: EpisodeState) -> int:
        """Commit an in-progress writer's snapshot and notify live subscribers."""
        with self.mutating(episode_id):
            with self.locked(episode_id) as path:
                current = EpisodeState.load(path)
                state.revision = max(current.revision, state.revision) + 1
                _stamp(state, len(current.graph.log))
                nav.assign_object_handles(state)
                state.save(path)
                revision = state.revision
        self._notify(episode_id)
        return revision

    def _condition(self, episode_id: str) -> threading.Condition:
        return self._conditions.setdefault(episode_id, threading.Condition())

    def _notify(self, episode_id: str) -> None:
        condition = self._condition(episode_id)
        with condition:
            condition.notify_all()

    async def subscribe(
        self, episode_id: str, after_revision: int
    ) -> AsyncIterator[EpisodeSnapshot]:
        """Yield coherent snapshots after each process-local commit."""
        condition = self._condition(episode_id)
        revision = after_revision
        while True:
            snapshot = self.read(episode_id)
            if snapshot.revision > revision:
                revision = snapshot.revision
                yield snapshot
                continue
            await asyncio.to_thread(self._wait, condition)

    @staticmethod
    def _wait(condition: threading.Condition) -> None:
        with condition:
            condition.wait(timeout=0.25)

    def write_status(
        self, episode_id: str, running: bool, error: str | None = None
    ) -> None:
        """Write one episode's process status."""
        with self.locked(episode_id) as path:
            state_models.write_status(path, running=running, error=error)

    @contextmanager
    def running(self, episode_id: str) -> Iterator[None]:
        """Mark a model run active while holding its process-owned execution lock.

        The operating system releases the lock on process exit. Status reads
        reconcile a saved running flag against that lock after a crash.
        """
        lock = FileLock(self.episode_dir(episode_id) / ".run.lock")
        try:
            lock.acquire(timeout=0)
        except Timeout as exc:
            raise a11.Status(
                code=a11.StatusCode.FAILED_PRECONDITION,
                message=f"episode {episode_id!r} already has an active run",
            ).to_exception() from exc
        try:
            self.write_status(episode_id, running=True)
            try:
                yield
            except BaseException as exc:
                self.write_status(
                    episode_id, running=False, error=str(exc) or "play stopped"
                )
                raise
            else:
                status = self.read_status(episode_id)
                self.write_status(episode_id, running=False, error=status.error)
        finally:
            lock.release()

    def read_status(self, episode_id: str) -> EpisodeStatus:
        """Read status and clear a running flag whose execution lock is free."""
        with self.locked(episode_id) as path:
            status_path = path / "dashboard" / "status.json"
            status = (
                EpisodeStatus.model_validate_json(status_path.read_text())
                if status_path.exists() else EpisodeStatus()
            )
            if status.running:
                lock = FileLock(path / ".run.lock")
                try:
                    lock.acquire(timeout=0)
                except Timeout:
                    return status
                try:
                    status.running = False
                    status.error = status.error or "play stopped"
                    state_models.write_atomic(status_path, status.model_dump_json())
                finally:
                    lock.release()
            return status

    def is_running(self, episode_id: str) -> bool:
        """Whether a run holds the episode, read without its state lock.

        A listing reads this beside a writer: ``status.json`` is written atomically, and a
        running flag whose execution lock is free reads as stopped and stays on disk.
        """
        path = self.episode_dir(episode_id)
        try:
            status = EpisodeStatus.model_validate_json(
                (path / "dashboard" / "status.json").read_text())
        except OSError:
            return False
        if not status.running:
            return False
        lock = FileLock(path / ".run.lock")
        try:
            lock.acquire(timeout=0)
        except Timeout:
            return True
        lock.release()
        return False


def _stamp(state: EpisodeState, logged: int) -> None:
    """Give each step record past the first ``logged`` the revision this write commits."""
    for record in state.graph.log[logged:]:
        if not record.revision:
            record.revision = state.revision


episodes = EpisodeRepository()
