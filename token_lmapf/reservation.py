from __future__ import annotations

from dataclasses import dataclass


XY = tuple[int, int]


@dataclass(frozen=True)
class Conflict:
    kind: str
    time: int
    other_agent: int


class ReservationTable:
    """Sparse space-time reservations with atomic validation and commit."""

    def __init__(self) -> None:
        self.vertices: dict[tuple[int, XY], int] = {}
        self.edges: dict[tuple[int, XY, XY], int] = {}
        self.by_agent: dict[int, set[tuple[str, tuple]]] = {}

    def conflict(self, agent: int, start_time: int, path: list[XY]) -> Conflict | None:
        if len(path) < 2:
            return None
        for step, (src, dst) in enumerate(zip(path[:-1], path[1:]), start=1):
            time = start_time + step
            other = self.vertices.get((time, dst))
            if other is not None and other != agent:
                return Conflict("vertex", time, other)
            other = self.edges.get((time, dst, src))
            if other is not None and other != agent:
                return Conflict("edge_swap", time, other)
        return None

    def commit(self, agent: int, start_time: int, path: list[XY]) -> Conflict | None:
        conflict = self.conflict(agent, start_time, path)
        if conflict is not None:
            return conflict
        self.release(agent, from_time=start_time + 1)
        owned = self.by_agent.setdefault(agent, set())
        for step, (src, dst) in enumerate(zip(path[:-1], path[1:]), start=1):
            time = start_time + step
            vertex_key = (time, dst)
            edge_key = (time, src, dst)
            self.vertices[vertex_key] = agent
            self.edges[edge_key] = agent
            owned.add(("v", vertex_key))
            owned.add(("e", edge_key))
        return None

    def release(self, agent: int, from_time: int = 0) -> None:
        owned = self.by_agent.get(agent, set())
        keep: set[tuple[str, tuple]] = set()
        for kind, key in owned:
            time = int(key[0])
            if time < from_time:
                keep.add((kind, key))
                continue
            table = self.vertices if kind == "v" else self.edges
            if table.get(key) == agent:
                del table[key]
        if keep:
            self.by_agent[agent] = keep
        else:
            self.by_agent.pop(agent, None)

    def clear_before(self, time: int) -> None:
        for agent in list(self.by_agent):
            owned = self.by_agent[agent]
            stale = {(kind, key) for kind, key in owned if int(key[0]) < time}
            for kind, key in stale:
                table = self.vertices if kind == "v" else self.edges
                if table.get(key) == agent:
                    del table[key]
            owned.difference_update(stale)
            if not owned:
                del self.by_agent[agent]

