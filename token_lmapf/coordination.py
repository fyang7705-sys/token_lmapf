from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .reservation import Conflict, ReservationSnapshot, ReservationTable, XY


TokenSource = Literal["policy", "prefix", "pibt", "wait"]


@dataclass(frozen=True)
class CandidateToken:
    code: Any
    actions: tuple[int, ...]
    source: TokenSource = "policy"
    # Phase-2 oracle (2A): fixed option duration in ticks. When set, the
    # token executes exactly this many decoded atoms and then finalizes
    # without consulting the stop head (oracle duration replaces the learned
    # stop decision).
    oracle_remaining: int | None = None
    # Online-dual mode: the policy termination head fired on the first
    # decoded atom, so the token ends right after it (no stepwise append).
    terminate_after: bool = False


@dataclass
class ActiveToken:
    code: Any
    actions: tuple[int, ...]
    path: tuple[XY, ...]
    source: TokenSource
    progress: float
    cursor: int = 0
    # Online-dual mode: the policy termination head fired on the last
    # decoded atom — once this atom executes, the token ends and the agent
    # re-decides (no stop-head check, no further stepwise appends).
    terminate_after: bool = False

    @property
    def finished(self) -> bool:
        return self.cursor >= len(self.actions)

    @property
    def next_action(self) -> int | None:
        return None if self.finished else self.actions[self.cursor]


@dataclass
class AgentExecutionState:
    position: XY
    planned_position: XY
    goal: XY
    task_start_time: int
    active: ActiveToken | None = None
    # Phase-2 oracle (2A): ticks remaining of a fixed-duration oracle token.
    # None = normal stop-head semantics. Decremented per decoded atom; on 0
    # the token finalizes as completed without consulting the stop head.
    oracle_remaining: int | None = None


@dataclass(frozen=True)
class _JournalEntry:
    agent: int
    reservations: ReservationSnapshot
    had_plan: bool
    plan: ActiveToken | None
    had_reason: bool
    reason: str | None


class PlanningTransaction:
    """In-place reservation transaction with per-agent journal rollback."""

    def __init__(self, reservations: ReservationTable):
        self.table = reservations
        self.plans: dict[int, ActiveToken | None] = {}
        self.reasons: dict[int, str] = {}
        self._journal: list[_JournalEntry] = []

    def marker(self) -> int:
        return len(self._journal)

    def _record(self, agent: int) -> None:
        self._journal.append(_JournalEntry(
            agent, self.table.snapshot(agent), agent in self.plans, self.plans.get(agent),
            agent in self.reasons, self.reasons.get(agent),
        ))

    def stage_hold(self, agent: int, time: int, position: XY, reason: str) -> list[Conflict]:
        conflicts = self.table.hold_conflicts(agent, time, position)
        existing_hold = self.table.terminal_holds.get(position)
        if existing_hold is not None and existing_hold[1] != agent:
            self._record(existing_hold[1])
        self._record(agent)
        self.table.force_hold(agent, time, position)
        self.plans[agent] = None
        self.reasons[agent] = reason
        return conflicts

    def stage_unplanned(self, agent: int, time: int, reason: str) -> None:
        self._record(agent)
        self.table.release_future(agent, time + 1, release_hold=True)
        self.plans[agent] = None
        self.reasons[agent] = reason

    def stage_plan(self, agent: int, time: int, token: ActiveToken, reason: str) -> bool:
        self._record(agent)
        conflicts = self.table.replace_plan(agent, time, list(token.path))
        if conflicts:
            self.rollback(len(self._journal) - 1)
            return False
        self.plans[agent] = token
        self.reasons[agent] = reason
        return True

    def rollback(self, marker: int) -> None:
        while len(self._journal) > marker:
            entry = self._journal.pop()
            self.table.restore(entry.agent, entry.reservations)
            if entry.had_plan:
                self.plans[entry.agent] = entry.plan
            else:
                self.plans.pop(entry.agent, None)
            if entry.had_reason:
                assert entry.reason is not None
                self.reasons[entry.agent] = entry.reason
            else:
                self.reasons.pop(entry.agent, None)

    def commit(self) -> None:
        self._journal.clear()
