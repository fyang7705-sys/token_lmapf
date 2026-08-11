from __future__ import annotations

from dataclasses import dataclass


XY = tuple[int, int]
ReservationKey = tuple[str, tuple]


@dataclass(frozen=True, order=True)
class Conflict:
    time: int
    kind: str
    other_agent: int


@dataclass(frozen=True)
class ReservationSnapshot:
    entries: tuple[ReservationKey, ...]
    hold: tuple[int, XY] | None


class ReservationTable:
    """Sparse vertex/edge reservations plus an indefinite terminal vertex hold."""

    def __init__(self) -> None:
        self.vertices: dict[tuple[int, XY], int] = {}
        self.vertices_by_cell: dict[XY, dict[int, int]] = {}
        self.edges: dict[tuple[int, XY, XY], int] = {}
        self.by_agent: dict[int, set[ReservationKey]] = {}
        self.terminal_holds: dict[XY, tuple[int, int]] = {}
        self.hold_by_agent: dict[int, tuple[int, XY]] = {}

    def clone(self) -> "ReservationTable":
        table = ReservationTable()
        table.vertices = dict(self.vertices)
        table.vertices_by_cell = {cell: dict(entries) for cell, entries in self.vertices_by_cell.items()}
        table.edges = dict(self.edges)
        table.by_agent = {agent: set(entries) for agent, entries in self.by_agent.items()}
        table.terminal_holds = dict(self.terminal_holds)
        table.hold_by_agent = dict(self.hold_by_agent)
        return table

    def snapshot(self, agent: int) -> ReservationSnapshot:
        return ReservationSnapshot(
            entries=tuple(sorted(self.by_agent.get(agent, ()))),
            hold=self.hold_by_agent.get(agent),
        )

    def restore(self, agent: int, snapshot: ReservationSnapshot) -> None:
        self.release(agent)
        owned: set[ReservationKey] = set()
        for kind, key in snapshot.entries:
            table = self.vertices if kind == "v" else self.edges
            table[key] = agent
            if kind == "v":
                time, cell = key
                self.vertices_by_cell.setdefault(cell, {})[time] = agent
            owned.add((kind, key))
        if owned:
            self.by_agent[agent] = owned
        if snapshot.hold is not None:
            start_time, cell = snapshot.hold
            self.terminal_holds[cell] = (start_time, agent)
            self.hold_by_agent[agent] = (start_time, cell)

    def conflicts(self, agent: int, start_time: int, path: list[XY], hold_end: bool = True) -> list[Conflict]:
        if not path:
            return []
        found: set[Conflict] = set()
        for step, (src, dst) in enumerate(zip(path[:-1], path[1:]), start=1):
            time = start_time + step
            other = self.vertices.get((time, dst))
            if other is not None and other != agent:
                found.add(Conflict(time, "vertex", other))
            hold = self.terminal_holds.get(dst)
            if hold is not None and hold[1] != agent and hold[0] <= time:
                found.add(Conflict(time, "vertex", hold[1]))
            if src != dst:
                other = self.edges.get((time, dst, src))
                if other is not None and other != agent:
                    found.add(Conflict(time, "edge_swap", other))

        if hold_end:
            end_time = start_time + len(path) - 1
            end = path[-1]
            hold = self.terminal_holds.get(end)
            if hold is not None and hold[1] != agent:
                found.add(Conflict(max(end_time, hold[0]), "vertex", hold[1]))
            for time, other in self.vertices_by_cell.get(end, {}).items():
                if time >= end_time and other != agent:
                    found.add(Conflict(time, "vertex", other))
        return sorted(found)

    def conflict(self, agent: int, start_time: int, path: list[XY]) -> Conflict | None:
        conflicts = self.conflicts(agent, start_time, path)
        return conflicts[0] if conflicts else None

    def hold_conflicts(self, agent: int, start_time: int, cell: XY) -> list[Conflict]:
        return self.conflicts(agent, start_time, [cell], hold_end=True)

    def replace_plan(self, agent: int, start_time: int, path: list[XY]) -> list[Conflict]:
        conflicts = self.conflicts(agent, start_time, path)
        if conflicts:
            return conflicts
        self.release_future(agent, start_time + 1, release_hold=True)
        owned = self.by_agent.setdefault(agent, set())
        for step, (src, dst) in enumerate(zip(path[:-1], path[1:]), start=1):
            time = start_time + step
            vertex_key = (time, dst)
            self.vertices[vertex_key] = agent
            self.vertices_by_cell.setdefault(dst, {})[time] = agent
            owned.add(("v", vertex_key))
            if src != dst:
                edge_key = (time, src, dst)
                self.edges[edge_key] = agent
                owned.add(("e", edge_key))
        self.force_hold(agent, start_time + len(path) - 1, path[-1])
        return []

    def commit(self, agent: int, start_time: int, path: list[XY]) -> Conflict | None:
        conflicts = self.replace_plan(agent, start_time, path)
        return conflicts[0] if conflicts else None

    def force_hold(self, agent: int, start_time: int, cell: XY) -> None:
        self.release_future(agent, start_time + 1, release_hold=True)
        self.terminal_holds[cell] = (start_time, agent)
        self.hold_by_agent[agent] = (start_time, cell)

    def release_hold(self, agent: int) -> None:
        hold = self.hold_by_agent.pop(agent, None)
        if hold is None:
            return
        _, cell = hold
        current = self.terminal_holds.get(cell)
        if current is not None and current[1] == agent:
            del self.terminal_holds[cell]

    def release_future(self, agent: int, from_time: int, release_hold: bool = False) -> None:
        owned = self.by_agent.get(agent, set())
        keep: set[ReservationKey] = set()
        for kind, key in owned:
            if int(key[0]) < from_time:
                keep.add((kind, key))
                continue
            table = self.vertices if kind == "v" else self.edges
            if table.get(key) == agent:
                del table[key]
                if kind == "v":
                    time, cell = key
                    by_time = self.vertices_by_cell[cell]
                    by_time.pop(time, None)
                    if not by_time:
                        del self.vertices_by_cell[cell]
        if keep:
            self.by_agent[agent] = keep
        else:
            self.by_agent.pop(agent, None)
        if release_hold:
            self.release_hold(agent)

    def release(self, agent: int, from_time: int = 0) -> None:
        self.release_future(agent, from_time, release_hold=from_time == 0)

    def clear_before(self, time: int) -> None:
        for agent in list(self.by_agent):
            owned = self.by_agent[agent]
            stale = {(kind, key) for kind, key in owned if int(key[0]) < time}
            for kind, key in stale:
                table = self.vertices if kind == "v" else self.edges
                if table.get(key) == agent:
                    del table[key]
                    if kind == "v":
                        key_time, cell = key
                        by_time = self.vertices_by_cell[cell]
                        by_time.pop(key_time, None)
                        if not by_time:
                            del self.vertices_by_cell[cell]
            owned.difference_update(stale)
            if not owned:
                del self.by_agent[agent]
