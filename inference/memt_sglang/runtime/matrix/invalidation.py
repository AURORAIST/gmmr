"""Invalidate memory roots by scope without exposing half-invalid state.

The coordinator owns the object dependency graph (who was derived from whom)
and performs only two kinds of mutation: dropping an Active Root and recording
the invalidation. Every fallible check runs *before* the Active Roots change, so
an injected failure leaves the previous, complete roots readable.
"""

from dataclasses import dataclass
from enum import StrEnum


class InvalidationScope(StrEnum):
    LOCAL = "local"
    UPSTREAM = "upstream"
    GLOBAL = "global"


class RebuildUnavailable(RuntimeError):
    def __init__(self, object_id):
        super().__init__(f"No rebuild source for object {object_id!r}")
        self.object_id = object_id


@dataclass(frozen=True)
class InvalidationResult:
    scope: InvalidationScope
    object_ids: tuple[str, ...]
    reason: str


class InvalidationCoordinator:
    def __init__(self, segments, *, ledger=None):
        self.segments = segments
        self.ledger = ledger if ledger is not None else getattr(segments, "_ledger", None)
        self._parents = {}
        self._sources = {}

    def register(self, object_id, *, parents=(), rebuild_source=None):
        self._parents[object_id] = set(parents)
        if rebuild_source is not None:
            self._sources[object_id] = rebuild_source
        return object_id

    def forget(self, object_id):
        self._parents.pop(object_id, None)
        self._sources.pop(object_id, None)

    def upstream(self, object_id):
        """Transitive dependents of ``object_id`` plus the object itself."""
        affected, frontier = {object_id}, [object_id]
        while frontier:
            current = frontier.pop()
            for candidate, parents in self._parents.items():
                if current in parents and candidate not in affected:
                    affected.add(candidate)
                    frontier.append(candidate)
        return tuple(sorted(affected))

    def plan(self, object_id, scope):
        """Return the active objects a scope would invalidate, deterministically."""
        scope = InvalidationScope(scope)
        if scope is InvalidationScope.LOCAL:
            candidates = (object_id,)
        elif scope is InvalidationScope.UPSTREAM:
            candidates = self.upstream(object_id)
        else:
            candidates = tuple(sorted(self.segments.active))
        return tuple(name for name in candidates if name in self.segments.active)

    def invalidate(self, object_id, scope, reason, *, hook=None, require_rebuild=False):
        scope = InvalidationScope(scope)
        # One critical section: planning, checks, injection and mutation all see
        # the same active set, and nothing mutates before the hook can fail.
        with self.segments._lock:
            affected = self.plan(object_id, scope)
            busy = self._writers(affected)
            if busy:
                raise RuntimeError(
                    "Cannot invalidate objects with active writers: " + ", ".join(busy)
                )
            if require_rebuild:
                for name in affected:
                    self.require_rebuild_source(name)
            if hook is not None:
                hook(affected)
            for name in affected:
                self.segments.drop(name)
                self.forget(name)
                if self.ledger is not None:
                    self.ledger.record_invalidation(name, f"{scope.value}: {reason}")
        return InvalidationResult(scope, affected, reason)

    def require_rebuild_source(self, object_id, *, source=None):
        origin = source if source is not None else self._sources.get(object_id)
        if origin is None:
            if self.ledger is not None:
                self.ledger.record_invalidation(object_id, "No rebuild source available")
            raise RebuildUnavailable(object_id)
        return origin

    def _writers(self, object_ids):
        writers = getattr(self.segments, "writers", ())
        return [name for name in object_ids if name in writers]
