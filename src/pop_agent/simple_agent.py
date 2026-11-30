"""Simplified fog-of-war + intra-room Dijkstra + Gemini Decisions PoP agent."""

from collections import deque; from collections.abc import Callable, Mapping, Sequence; from contextlib import nullcontext; import heapq, json, os, tempfile, time
from pathlib import Path; from typing import Any; from absl import app, flags, logging; from dotenv import load_dotenv; from google import genai
from pop_agent.pi_client import PiBridgeClient; from pop_agent.recorder import BackgroundFrameRecorder, finalize_video

_DIRS, _LEDGE = ("left", "right", "up", "down"), frozenset(".TPBbLDpSt+H-~EO")
_EXITS = (("GO_LEFT", "left"), ("GO_RIGHT", "right"), ("GO_UP", "up"), ("GO_DOWN", "down"))
_INST = "Select the best room goal from fog_of_war, target_exit_dir, and history. Pick up S unarmed, drink H/+ when hurt, press B for gates/exit_doors, fight guards only armed, enter open exit_door."
_tiles = lambda st, cs: [(r, c) for r, rw in enumerate(st.get("grid", [])) for c, ch in enumerate(str(rw)) if ch in cs]
_pct = lambda vs, p: (lambda s, i: s[int(i)] * (1 - (i - int(i))) + s[min(int(i) + 1, len(s) - 1)] * (i - int(i)))(sorted(vs), (len(vs) - 1) * p / 100.0) if vs else 0.0


class SimpleFogMap:
  """Zero-spoiler fog-of-war map populated strictly from live ``/state`` observations."""

  def __init__(self) -> None:
    """Initializes an empty fog-of-war room graph."""
    self.rooms: dict[int, dict[str, Any]] = {}; self.visit_counts: dict[int, int] = {}; self.pressed_buttons: set[tuple[int, int, int]] = set(); self.noop_buttons: set[tuple[int, int, int]] = set(); self.blocked_exits: set[tuple[int, int, str]] = set(); self.fatal_pits: set[tuple[int, int, str]] = set()

  @property
  def guard_rooms(self) -> list[int]: return sorted(rm for rm, info in self.rooms.items() if info.get("guard_alive"))
  @property
  def sword_rooms(self) -> list[int]: return sorted(rm for rm, info in self.rooms.items() if info.get("swords") or info.get("had_sword"))
  @property
  def exit_rooms(self) -> list[int]: return sorted(rm for rm, info in self.rooms.items() if info.get("exit_doors"))
  def observe(self, state: Mapping[str, Any], died: bool = False) -> None:
    """Records live ``/state`` telemetry for ``drawn_room`` only."""
    if (rm := int(state.get("drawn_room", 0) or 0)) <= 0: return
    self.visit_counts[rm] = self.visit_counts.get(rm, 0) + 1; links, gates, g, e = state.get("room_links", {}), [dict(x) for x in state.get("gates", [])], state.get("guard", {}), self.rooms.setdefault(rm, {"deaths": 0, "guard_alive": False})
    e.update({"grid": [str(r) for r in state.get("grid", [])], "room_links": {d: int(links.get(d, 0) or 0) for d in _DIRS}, "above_bottom_row": str(state.get("above_bottom_row", "")), "below_top_row": str(state.get("below_top_row", "")), "left_edge_col": str(state.get("left_edge_col", "")), "right_edge_col": str(state.get("right_edge_col", "")), "exit_doors": [(int(x["row"]), int(x["col"]), bool(x.get("is_open"))) for x in gates if x.get("type") == "exit_door"], "non_exit_gates": [(int(x["row"]), int(x["col"]), bool(x.get("is_open"))) for x in gates if x.get("type") != "exit_door"], "swords": [] if state.get("have_sword") else _tiles(state, "S"), "buttons": _tiles(state, "B")}); e["had_sword"] = e.get("had_sword") or list(e["swords"])
    (e.__setitem__("guard_alive", bool(g.get("alive", False))), e.__setitem__("guard_rc", (g.get("row"), g.get("col"))), e.__setitem__("had_guard", e.get("had_guard") or e["guard_alive"])) if int(g.get("room", 0) or 0) == rm else None; (e.__setitem__("deaths", int(e.get("deaths", 0)) + 1) if died else None)
  def record_button_pressed(self, room: int, row: int, col: int, opened_gate: bool = True) -> None:
    if room > 0 and row >= 0 and col >= 0: self.pressed_buttons.add((room, row, col)); (self.noop_buttons.discard if opened_gate else self.noop_buttons.add)((room, row, col))
  def reset_dynamic_state(self) -> None: self.pressed_buttons.clear(); self.noop_buttons.clear(); self.blocked_exits.clear(); [e.update({"swords": list(e.get("had_sword", ())), "guard_alive": bool(e.get("had_guard", False))}) for e in self.rooms.values()]
  def open_exit_rows(self, room: int, d: str) -> list[int]:
    """Returns unblocked walkable row indices in ``room`` for ``d``."""
    info = self.rooms.get(room); grid = info.get("grid", []) if info else []
    if d in ("up", "down"): ab = str(info.get("above_bottom_row", "")) if info else ""; return ([0] if grid and any(grid[0][c] not in ("_", "s", "W", "G") and ((ab[c] in ("_", "L") and any(0 <= c + dx < len(ab) and ab[c + dx] in _LEDGE for dx in (-1, 1))) or (ab[c] in _LEDGE and any(0 <= c + dx < len(ab) and ab[c + dx] in ("_", "L") and grid[0][c + dx] in ("_", "s") for dx in (-1, 1)))) for c in range(min(len(ab), len(grid[0])))) and (room, 0, "up") not in self.blocked_exits else []) if d == "up" else ([2] if len(grid) > 2 and any(c in grid[2] for c in ("_", "L")) and (room, 2, "down") not in self.blocked_exits else [])
    if not grid: return [] if any((room, r, d) in self.blocked_exits for r in range(3)) else [0]
    edge, idx, reach = str(info.get(f"{d}_edge_col", "")), (0 if d == "left" else 9), (lambda rs: next((ch != "W" for ch in (rs if d == "left" else reversed(rs)) if ch != "_"), False))
    return [r for r, rs in enumerate(grid) if not (len(edge) > r and edge[r] in ("G", "W")) and (room, r, d) not in self.blocked_exits and (reach(rs) or (len(edge) > r and edge[r] in _LEDGE and len(rs) > idx and rs[idx] == "_" and r + 1 < len(grid) and len(grid[r + 1]) > idx and grid[r + 1][idx] not in ("_", "W", "s") and (room, r + 1, d) not in self.blocked_exits))]
  def bfs_paths(self, room: int, avoid_guards: bool) -> dict[int, list[tuple[str, int]]]:
    if room not in self.rooms: return {}
    g_set, paths, q = (set(self.guard_rooms) if avoid_guards else set()), {room: []}, deque([room])
    while q:
      rm = q.popleft()
      for d in _DIRS:
        if (not avoid_guards or rm == room or not self.rooms[rm].get("guard_alive")) and self.open_exit_rows(rm, d) and (dst := int(self.rooms[rm]["room_links"].get(d, 0) or 0)) in self.rooms and dst not in paths and dst not in g_set: paths[dst] = paths[rm] + [(d, dst)]; q.append(dst)
    return paths
  def recommended_exit_dir(self, state: Mapping[str, Any], entered_from: int | None = None) -> str:
    """Returns BFS exit direction toward sword, exit door, guard, or frontier."""
    room, sword = int(state.get("drawn_room", 0) or 0), bool(state.get("have_sword"))
    if room not in self.rooms: return ""
    g_set, ordered = (set(self.guard_rooms) if not sword else set()), sorted(self.bfs_paths(room, not sword).items(), key=lambda x: (len(x[1]), x[0]))
    if (tgt := next((p[0][0].upper() if p else "" for rm, p in ordered if (self.rooms[rm].get("swords") if not sword else any(o for _, _, o in self.rooms[rm].get("exit_doors", [])))), None)) is not None: return tgt
    if sword and self.rooms[room].get("exit_doors") and any((room, r, c) not in self.noop_buttons for r, c in self.rooms[room].get("buttons", ())): return ""
    if sword and (g_tgt := next((p[0][0].upper() if p else "" for rm, p in ordered if self.rooms[rm].get("guard_alive")), None)) is not None: return g_tgt
    cur = self.rooms[room]
    if (open_d := next((d.upper() for d, ek, gc in (("left", "left_edge_col", 0), ("right", "right_edge_col", 9)) if ("O" in str(cur.get(ek, "")) or any(c == gc and o for _, c, o in cur.get("non_exit_gates", ()))) and int(cur["room_links"].get(d, 0) or 0) > 0 and (cur["room_links"][d] not in self.rooms or (sword and cur.get("buttons") and cur["room_links"][d] != entered_from)) and cur["room_links"][d] not in g_set and self.open_exit_rows(room, d)), None)): return open_d
    return next((p[0][0].upper() if p else "" for rm, p in ordered if sword and self.rooms[rm].get("exit_doors")), next((((p[0][0] if p else u[0]).upper()) for rm, p in ordered if (u := [d for d in _DIRS if self.open_exit_rows(rm, d) and int(self.rooms[rm]["room_links"].get(d, 0) or 0) > 0 and self.rooms[rm]["room_links"][d] not in self.rooms and self.rooms[rm]["room_links"][d] not in g_set])), ""))
  def render_context_map(self, current_room: int, recent_rooms: Sequence[int] = ()) -> str:
    """Renders a compact fog-of-war map and recent room trail for ``gemini-decision-1``."""
    u = "?UNVISITED"; rows = [f"{'*' if rm == current_room else ''}rm{rm}(v={self.visit_counts.get(rm, 0)}){''.join(t for t, c in (('[SWORD]', i.get('swords')), ('[GUARD]', i.get('guard_alive')), ('[EXIT]', i.get('exit_doors')), ('[BTN]', i.get('buttons'))) if c)}:ex[{','.join(f'{d}->{dst if dst in self.rooms else u}' for d, dst in i['room_links'].items() if dst > 0 and self.open_exit_rows(rm, d))}]" for rm, i in sorted(self.rooms.items())]
    return f"recent_rooms: {'->'.join(str(r) for r in recent_rooms[-6:]) or 'none'}\n" + "\n".join(rows)
  def to_dict(self) -> dict[str, Any]:
    """Serializes the discovered fog-of-war map and landmarks to JSON."""
    return {"visited_rooms": sorted(self.rooms), "visit_counts": {str(k): v for k, v in sorted(self.visit_counts.items())}, "sword_rooms": self.sword_rooms, "exit_rooms": self.exit_rooms, "guard_rooms": self.guard_rooms, "pressed_buttons": [list(x) for x in sorted(self.pressed_buttons)], "noop_buttons": [list(x) for x in sorted(self.noop_buttons)], "blocked_exits": [list(x) for x in sorted(self.blocked_exits)], "fatal_pits": [list(x) for x in sorted(self.fatal_pits)], "rooms": {str(rm): {**info, "open_exits": {d: self.open_exit_rows(rm, d) for d in _DIRS if int(info["room_links"].get(d, 0) or 0) > 0}} for rm, info in sorted(self.rooms.items())}}
  def save(self, path: str | Path) -> None:
    """Saves discovered static room knowledge and landmarks to JSON."""
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
  @classmethod
  def load(cls, path: str | Path) -> "SimpleFogMap":
    """Loads persisted static room knowledge, resetting transient attempt state."""
    fog = cls()
    if not path or not (p := Path(path)).is_file(): return fog
    d = json.loads(p.read_text(encoding="utf-8")); fog.fatal_pits = {(int(x[0]), int(x[1]), str(x[2])) for x in d.get("fatal_pits", ()) if len(x) == 3}
    for k, v in d.get("rooms", {}).items():
      e = dict(v); sw = [tuple(x) for x in (e.get("had_sword") or e.get("swords") or ())]; hg = bool(e.get("had_guard") or e.get("guard_alive"))
      e.update({"grid": [str(r) for r in e.get("grid", ())], "room_links": {str(dk): int(dv or 0) for dk, dv in e.get("room_links", {}).items()}, "exit_doors": [(int(x[0]), int(x[1]), False) for x in e.get("exit_doors", ())], "non_exit_gates": [(int(x[0]), int(x[1]), False) for x in e.get("non_exit_gates", ())], "buttons": [tuple(x) for x in e.get("buttons", ())], "swords": sw, "had_sword": list(sw), "guard_alive": hg, "had_guard": hg, "deaths": int(e.get("deaths", 0))}); fog.rooms[int(k)] = e
    return fog
def _walkable_fn(state: Mapping[str, Any], grc: tuple[int, int] | None) -> Callable[[int, int], bool]:
  grid, below, gates = [str(r) for r in state.get("grid", [])], str(state.get("below_top_row", "")), state.get("gates", [])
  cg, og = {(int(g["row"]), int(g["col"])) for g in gates if g.get("type") != "exit_door" and not g.get("is_open")}, {(int(g["row"]), int(g["col"])) for g in gates if g.get("is_open")}
  return lambda r, c: 0 <= r < len(grid) and 0 <= c < len(grid[r]) and grid[r][c] not in ("_", "s", "W") and (r, c) not in cg and not (grid[r][c] == "G" and (r, c) not in og) and (grc is None or (r, c) != grc) and not (grid[r][c] == "L" and ((r < len(grid) - 1 and c < len(grid[r + 1]) and grid[r + 1][c] in ("_", "s")) or (r == 2 and c < len(below) and below[c] in ("_", "s"))))


def _dijkstra(state: Mapping[str, Any], fog: SimpleFogMap | None) -> tuple[dict[Any, int], dict[Any, tuple[Any, str, Any]], tuple[int, int] | None, tuple[int, int]]:
  kid, grid, g, room = state.get("kid", {}), [str(r) for r in state.get("grid", [])], state.get("guard", {}), int(state.get("drawn_room", 0) or 0)
  kr, kc, kx = kid.get("row"), kid.get("col"), int(kid.get("x", 0) or 0)
  if isinstance(kr, int) and isinstance(kc, int) and 0 <= kr < len(grid) and 0 < kx < 210 and ((kc <= 1 and kx >= 140) or (kc >= 8 and kx < 100) or (0 <= kc < len(grid[kr]) and grid[kr][kc] in ("W", "G"))): kc = min(10 if kc >= 8 and kx >= 198 else 9, max(-1 if kx < 58 else 0, (kx - 58) // 14))
  if not isinstance(kr, int) or not isinstance(kc, int) or not (0 <= kr < len(grid) and -1 <= kc <= 10): return {}, {}, None, (-1, -1)
  grc = (g["row"], min(9, max(0, (int(g["x"]) - 58) // 14)) if (g["col"] < 0 or g["col"] >= 10) and isinstance(g.get("x"), int) and int(g["x"]) > 0 else g["col"]) if g.get("alive") and int(g.get("room", 0) or 0) == room and isinstance(g.get("row"), int) and isinstance(g.get("col"), int) else None
  start, walk, links = (kr, kc), _walkable_fn(state, grc), state.get("room_links", {})
  le, re, abv, blw = str(state.get("left_edge_col", "")), str(state.get("right_edge_col", "")), str(state.get("above_bottom_row", "")), str(state.get("below_top_row", ""))
  unarmed_g, blk = (set(fog.guard_rooms) if fog and not state.get("have_sword") else set()), (set(fog.blocked_exits) if fog else set())
  d_info = fog.rooms.get(int(links.get("down", 0) or 0)) if fog else None; d_g = d_info.get("grid", []) if d_info else []; d_r1, d_r2 = (str(d_g[1]) if len(d_g) > 1 else ""), (str(d_g[2]) if len(d_g) > 2 else "")
  def _dead_row(dst: int, ri: int, d: str) -> bool:
    if not fog or dst not in fog.rooms or d not in ("left", "right"): return False
    inf = fog.rooms[dst]; dg, ic, stp = inf.get("grid", []), 9 if d == "left" else 0, -1 if d == "left" else 1
    if ri >= len(dg) or ic >= len(dg[ri]): return False
    ab = str(inf.get("above_bottom_row", "")) if ri == 0 and int(inf["room_links"].get("up", 0) or 0) > 0 else ""
    stop = next((c for c in range(ic, -1 if d == "left" else 10, stp) if dg[ri][c] in ("W", "G", "_", "s", "B", "S", "E") or (ri > 0 and dg[ri - 1][c] == "_") or (c < len(ab) and ab[c] == "_")), -1)
    return 0 <= stop < 10 and ((dg[ri][stop] == "W" and (ri == 0 or (dg[ri - 1][stop] != "_" and not (0 <= stop - stp < 10 and dg[ri - 1][stop - stp] in ("_", "L") and dg[ri - 1][stop] not in ("_", "s", "W", "G"))))) or (dg[ri][stop] == "_" and (ri == 2 or (ri + 1 < len(dg) and dg[ri + 1][stop] in ("_", "s", "W") and not (0 <= stop + 3 * stp < 10 and dg[ri + 1][stop + 2 * stp] not in ("_", "s", "W") and dg[ri + 1][stop + 3 * stp] not in ("_", "s", "W")))) and all(0 <= stop + k * stp < 10 and dg[ri][stop + k * stp] in ("_", "s") for k in range(4))))
  can_x = lambda ri, d: (dst := int(links.get(d, 0) or 0)) > 0 and dst not in unarmed_g and (room, ri, d) not in blk and not _dead_row(dst, ri, d)
  e_ok = lambda es, row, req=False: (len(es) > row or not req) if (len(es) <= row or es[row] not in ("_", "s", "W", "G")) else (not req and es[row] == "_" and len(es) > row + 1 and es[row + 1] in (_LEDGE - {"L"}))
  dist: dict[Any, int] = {start: 0}; prev: dict[Any, tuple[Any, str, Any]] = {}; seq, heap = 0, [(0, 0, start)]
  def _rel(u: Any, du: int, v: Any, cost: int, kind: str, pl: Any) -> None:
    nonlocal seq
    nc = du + cost + (15 if isinstance(v, tuple) and 0 <= v[0] < len(grid) and 0 <= v[1] < len(grid[v[0]]) and grid[v[0]][v[1]] == "b" else 0)
    if nc < dist.get(v, 10**9): dist[v], prev[v] = nc, (u, kind, pl); seq += 1; heapq.heappush(heap, (nc, seq, v))
  _relj = lambda u, du, lc, cc, ed, es, cost, sk, dch: _rel(u, du, (u[0], lc), cost, "skill", (sk, {"dir": dch})) if (0 <= lc < 10 and walk(u[0], lc)) else (_rel(u, du, f"GO_{ed.upper()}", cost, "skill", (sk, {"dir": dch})) if (lc == cc and can_x(u[0], ed) and e_ok(es, u[0], True)) else None)
  while heap:
    du, _, u = heapq.heappop(heap)
    if du != dist.get(u) or not isinstance(u, tuple): continue
    r, c = u
    if c in (-1, 10):
      ed, es, ic = ("left", le, 0) if c == -1 else ("right", re, 9)
      if can_x(r, ed) and (e_ok(es, r) or grid[r][ic] == "O" or (c == -1 and 0 < kx < 72 and len(es) > r and es[r] == "G")): _rel(u, du, f"GO_{ed.upper()}", 1, "walk_exit", {"col": c})
      if walk(r, ic): _rel(u, du, (r, ic), 1, "walk", None)
      elif r in (0, 1) and grid[r][ic] == "_" and walk(r + 1, ic) and (len(es) <= r or es[r] != "G"): _rel(u, du, (r + 1, ic), 4, "skill", ("safe_hang_drop", {"dir": "R" if c == -1 else "L"}))
      continue
    for dc, dch, ed, es, cc, ec in ((-1, "L", "left", le, -1, 0), (1, "R", "right", re, 10, 9)):
      if 0 <= c + dc < 10 and walk(r, c + dc): _rel(u, du, (r, c + dc), 1, "walk", None)
      if c == ec and can_x(r, ed) and (e_ok(es, r) or grid[r][ec] == "O") and grid[r][ec] not in ("_", "s", "W", "G"): _rel(u, du, f"GO_{ed.upper()}", 1, "walk_exit", {"col": cc})
      if 0 <= c + dc < 10 and grid[r][c + dc] in ("_", "s", "L"): _relj(u, du, c + 2 * dc, cc, ed, es, 18 if (0 <= c + 3 * dc < 10 and grid[r][c + 3 * dc] in ("s", "b")) else 4, "standing_jump", dch)
      if 0 <= c + 2 * dc < 10 and grid[r][c + dc] in ("_", "L") and grid[r][c + 2 * dc] in ("_", "L"): _relj(u, du, c + 3 * dc, cc, ed, es, 4, "standing_jump", dch)
      if (walk(r, c) or u == start) and 0 <= c - dc < 10 and walk(r, c - dc):
        rjc = 8 if ((0 <= (bc := c - 3 * dc) < 10 and grid[r][bc] in ("W", "G")) or (bc in (-1, 10) and len(es_b := le if bc == -1 else re) > r and es_b[r] in ("W", "G", "_", "s"))) else 5
        for w in (2, 3, 4): (all(0 <= c + k * dc < 10 and (grid[r][c + k * dc] in ("_", "s", "L") or (k > 1 and (grid[r][c + k * dc] == "b" or (w == 4 and any(0 <= c + j * dc < 10 and grid[r][c + j * dc] == "b" for j in (2, 3, 4)) and walk(r, c + k * dc))))) for k in range(1, w + 1)) and _relj(u, du, c + (w + 1) * dc, cc, ed, es, rjc, "running_jump", dch))
        if r < 2 and 0 <= c + 4 * dc < 10 and all(grid[r][c + k * dc] == "_" for k in (1, 2, 3)) and grid[r + 1][c + dc] == "_" and grid[r + 1][c + 2 * dc] == "_" and walk(r + 1, c + 3 * dc) and walk(r + 1, c + 4 * dc): _rel(u, du, (r + 1, c + 3 * dc), 6, "skill", ("standing_jump", {"dir": dch}))
      if (walk(r, c) or u == start) and 0 <= c + dc < 10 and walk(r, c + dc) and 0 <= c - 2 * dc < 10 and grid[r][c - 2 * dc] in ("W", "G", "O") and all(0 <= c + (k + 1) * dc < 10 and grid[r][c + (k + 1) * dc] in ("_", "s", "L") for k in range(1, 4)): _relj(u, du, c + 5 * dc, cc, ed, es, 5, "running_jump", dch)
      if r > 0 and grid[r - 1][c] == "_":
        if 0 <= c + dc < 10 and walk(r - 1, c + dc): _rel(u, du, (r - 1, c + dc), 4, "skill", ("climb_ledge", {"dir": dch}))
        elif c == ec and len(es) > r - 1 and es[r - 1] in _LEDGE and can_x(r - 1, ed): _rel(u, du, f"GO_{ed.upper()}", 4, "skill", ("climb_ledge", {"dir": dch}))
      if r > 0 and 0 <= c - dc < 10 and grid[r - 1][c] in _LEDGE and grid[r - 1][c - dc] == "_" and grid[r][c - dc] == "_" and walk(r - 1, c): _rel(u, du, (r - 1, c), 4, "skill", ("climb_ledge", {"dir": dch}))
      if r == 0 and can_x(0, "up") and len(abv) > c and ((abv[c] in ("_", "L") and 0 <= c + dc < len(abv) and abv[c + dc] in _LEDGE) or (abv[c] in _LEDGE and 0 <= c - dc < len(abv) and abv[c - dc] in ("_", "L") and not walk(0, c - dc))): _rel(u, du, "GO_UP", 4, "skill", ("climb_ledge", {"dir": dch}))
      if 0 <= (pc := c + dc) < 10 and grid[r][pc] == "_" and (fog is None or (room, r, f"safe_hang_drop_{dch}") not in fog.fatal_pits):
        if r in (0, 1) and (walk(r + 1, pc) or (bool(state.get("have_sword")) and (r + 1, pc) == grc)): _rel(u, du, (r + 1, pc), 4, "skill", ("safe_hang_drop", {"dir": dch}))
        elif r == 2 and can_x(2, "down") and len(blw) > pc and (blw[pc] in (_LEDGE - {"L"}) or (blw[pc] == "_" and (not (len(d_r1) > pc and d_r1[pc] in ("_", "s")) or (len(d_r2) > pc and d_r2[pc] not in ("_", "s", "W"))))): _rel(u, du, "GO_DOWN", 4 if blw[pc] != "_" else (14 if (len(d_r1) > pc and d_r1[pc] in ("_", "s")) else 10), "skill", ("safe_hang_drop", {"dir": dch}))
    for lc in (c, c - 1, c + 1): (0 <= lc < 10 and grid[r][lc] == "L" and ((r < 2 and walk(r + 1, lc) and _rel(u, du, (r + 1, lc), 6, "loose_drop", {"col": lc})) or (r == 2 and can_x(2, "down") and (len(blw) <= lc or blw[lc] != "s") and _rel(u, du, "GO_DOWN", 4, "loose_drop", {"col": lc}))))
  return dist, prev, grc, start
def _path(prev: Mapping[Any, tuple[Any, str, Any]], start: tuple[int, int], target: Any) -> list[tuple[str, Any, Any]]:
  steps: list[tuple[str, Any, Any]] = []
  while target != start: p, k, pl = prev[target]; steps.append((k, target, pl)); target = p
  return list(reversed(steps))
def _flee_and_targets(state: Mapping[str, Any], fog: SimpleFogMap | None, dist: Mapping[Any, int], prev: Mapping[Any, tuple[Any, str, Any]], grc: tuple[int, int] | None, start: tuple[int, int]) -> tuple[tuple[bool, str, dict[str, Any]] | None, dict[str, tuple[Any, str]]]:
  flee, room, links = None, int(state.get("drawn_room", 0) or 0), state.get("room_links", {})
  if not state.get("have_sword") and grc is not None and grc[0] == start[0]:
    gx, kx = int(state.get("guard", {}).get("x", 0) or 0), int(state.get("kid", {}).get("x", 0) or 0)
    step = -1 if (gx > kx or (gx == kx and grc[1] >= start[1])) else 1; fdir, eg = ("L", "GO_LEFT") if step == -1 else ("R", "GO_RIGHT")
    if eg in dist and all(s[0] in ("walk", "walk_exit") for s in _path(prev, start, eg)): flee = (True, "walk_to", {"col": -1 if step == -1 else 10})
    else:
      walk, col = _walkable_fn(state, grc), start[1]
      while 0 <= col + step < 10 and walk(start[0], col + step): col += step
      flee = (True, "walk_to", {"col": col}) if col != start[1] else next(((True, pl[0], dict(pl[1])) for _, (p, k, pl) in prev.items() if p == start and k == "skill" and pl[1].get("dir") == fdir), next(((False, pl[0], dict(pl[1])) for _, (p, k, pl) in prev.items() if p == start and k == "skill"), None))
  out: dict[str, tuple[Any, str]] = {g: (g, f"Exit {d} to rm{int(links.get(d, 0) or 0)}") for g, d in _EXITS if g in dist}
  ng = [g for g in state.get("gates", []) if g.get("type") != "exit_door"]; closed = (any(not g.get("is_open") for g in ng) if ng else any("G" in str(r) for r in state.get("grid", []))) or "G" in str(state.get("left_edge_col", "")) + str(state.get("right_edge_col", "")) or (bool(fog) and any(x[0] == room for x in fog.blocked_exits))
  sup, pr = (set(fog.noop_buttons) if fog else set()) | (set() if closed or not fog else set(fog.pressed_buttons)), (set(fog.pressed_buttons) if fog else set())
  btns = [(r, c) for r, c in _tiles(state, "B") if (r, c) in dist and (room, r, c) not in sup]
  if btns: b = min(btns, key=lambda rc: ((room, rc[0], rc[1]) in pr, rc == start, dist[rc])); out["PRESS_BUTTON"] = (b, f"Press button r={b[0]} c={b[1]}")
  sw = [] if state.get("have_sword") else [rc for rc in _tiles(state, "S") if rc in dist]
  if sw: s = min(sw, key=lambda rc: dist[rc]); out["PICKUP_SWORD"] = (s, f"Standing ON sword at r={s[0]} c={s[1]}: pick up sword NOW!" if dist[s] == 0 else f"Pick up sword r={s[0]} c={s[1]}")
  hp, hpm = int(state.get("hitp_curr", 0) or 0), int(state.get("hitp_max", 0) or 0) or int(state.get("hitp_curr", 0) or 0)
  if (pots := [(r, c) for r, c in _tiles(state, "H" + ("+" if hp < hpm else "")) if (r, c) in dist]): pt = min(pots, key=lambda rc: (0 if str(state.get("grid", [])[rc[0]])[rc[1]] == "H" else 1, dist[rc])); out["DRINK_POTION"] = (pt, f"Drink potion r={pt[0]} c={pt[1]}")
  if state.get("have_sword") and grc is not None:
    cs = [(grc[0], gc) for gc in (grc[1], grc[1] - 1, grc[1] + 1) if 0 <= gc < 10 and (grc[0], gc) in dist]
    if cs: out["FIGHT_GUARD"] = (min(cs, key=lambda rc: dist[rc]), f"Fight guard r={grc[0]} c={grc[1]}")
  all_d = [g for g in state.get("gates", []) if g.get("type") == "exit_door"]; open_d = [g for g in all_d if g.get("is_open")]
  doors = sorted([(int(g["row"]), int(g["col"])) for g in open_d if (int(g["row"]), int(g["col"])) in dist], key=lambda rc: (dist[rc], 0 if any(d.get("row") == rc[0] and d.get("col") == rc[1] and d.get("tile_id") == 16 for d in open_d) else 1)) if all_d else sorted([rc for rc in _tiles(state, "E") if rc in dist], key=lambda rc: dist[rc])
  if doors: out["ENTER_EXIT_DOOR"] = (doors[0], f"Enter exit door r={doors[0][0]} c={doors[0][1]}")
  return flee, out
def available_goals(state: Mapping[str, Any], fog: SimpleFogMap | None = None) -> dict[str, str]:
  """Returns reachable room-level goals mapped to concise descriptions."""
  dist, prev, grc, start = _dijkstra(state, fog)
  if start == (-1, -1): return {}
  flee, t = _flee_and_targets(state, fog, dist, prev, grc, start)
  if flee is not None and flee[0]: return {"FLEE_GUARD": "Flee immediately away from armed guard while unarmed"}
  if state.get("have_sword") and grc is not None and grc[0] == start[0] and "FIGHT_GUARD" in t and all(s[0] == "walk" for s in _path(prev, start, t["FIGHT_GUARD"][0])): return {"FIGHT_GUARD": t["FIGHT_GUARD"][1]}
  if "PICKUP_SWORD" in t and dist[t["PICKUP_SWORD"][0]] == 0: return {"PICKUP_SWORD": t["PICKUP_SWORD"][1]}
  if "DRINK_POTION" in t and (str(state.get("grid", [])[t["DRINK_POTION"][0][0]])[t["DRINK_POTION"][0][1]] == "H" or dist[t["DRINK_POTION"][0]] <= 1): return {"DRINK_POTION": t["DRINK_POTION"][1]}
  goals = {k: desc for k, (_, desc) in t.items()}
  return {**goals, "FLEE_GUARD": "Escape away from armed guard while unarmed"} if flee is not None else goals
def next_step(state: Mapping[str, Any], goal: str, fog: SimpleFogMap | None = None) -> tuple[str, dict[str, Any]]:
  """Translates ``goal`` into the next concrete ``(skill, kwargs)`` step."""
  dist, prev, grc, start = _dijkstra(state, fog); flee, t = _flee_and_targets(state, fog, dist, prev, grc, start)
  if goal == "FLEE_GUARD":
    if flee is None: raise ValueError("Goal 'FLEE_GUARD' is unavailable.")
    return flee[1], flee[2]
  if goal not in t: raise ValueError(f"Goal {goal!r} is unreachable.")
  steps, i = _path(prev, start, t[goal][0]), 0
  if goal == "FIGHT_GUARD" and state.get("have_sword") and grc is not None and grc[0] == start[0] and all(s[0] == "walk" for s in steps): return ("fight_guard", {"max_sec": 25.0})
  while i < len(steps) and steps[i][0] == "walk": i += 1
  if not steps or i == len(steps):
    col = start[1] if not steps else steps[i - 1][1][1]
    return ("pickup", {}) if goal == "PICKUP_SWORD" and not steps else (("drink_potion", {"col": col}) if goal == "DRINK_POTION" else (("enter_exit_door", {"col": col}) if goal == "ENTER_EXIT_DOOR" else (("fight_guard", {"max_sec": 25.0}) if goal == "FIGHT_GUARD" else ("walk_to", {"col": col}))))
  if i > 0: return ("walk_to", dict(steps[i][2])) if steps[i][0] == "walk_exit" else ("walk_to", {"col": steps[i - 1][1][1]})
  return ("walk_to", dict(steps[0][2])) if steps[0][0] in ("walk_exit", "loose_drop") else (steps[0][2][0], dict(steps[0][2][1]))
def _decide(client: Any, model: str, state: Mapping[str, Any], goals: Mapping[str, str], fog: SimpleFogMap, hist: Sequence[str], rm_t: int = 0, entered_from: int | None = None, recent_rooms: Sequence[int] = ()) -> tuple[str, float, float, int]:
  if len(goals) == 1: return next(iter(goals)), 1.0, 0.0, 0
  rm, sw, kid = int(state.get("drawn_room", 0) or 0), bool(state.get("have_sword")), state.get("kid", {})
  ordered, g_set = sorted(fog.bfs_paths(rm, not sw).items(), key=lambda x: (len(x[1]), x[0])), (set() if sw else set(fog.guard_rooms))
  front = "; ".join(("here" if not p else f"go {p[0][0]}({'->'.join(f'{d}:{n}' for d, n in p)})") + f"->rm{r}[{','.join(f'{d}->{dst}' for d, dst in u)}]" for r, p in ordered if (u := [(d, int(fog.rooms[r]["room_links"].get(d, 0) or 0)) for d in _DIRS if fog.open_exit_rows(r, d) and int(fog.rooms[r]["room_links"].get(d, 0) or 0) > 0 and fog.rooms[r]["room_links"][d] not in fog.rooms and fog.rooms[r]["room_links"][d] not in g_set]))
  tgts = [f"{lbl}@rm{r}:{'here' if not p else p[0][0]}" for r, p in ordered for lbl, cnd in (("Sword", not sw and fog.rooms[r].get("swords")), ("ExitOpen", sw and any(o for _, _, o in fog.rooms[r].get("exit_doors", []))), ("Guard", fog.rooms[r].get("guard_alive")), ("Button", fog.rooms[r].get("buttons"))) if cnd]
  prompt = f"target_exit_dir: {fog.recommended_exit_dir(state, entered_from) or 'none'} entered_from: {entered_from or 'none'}\nfrontier: {front or 'none'}\ntargets: {'; '.join(tgts) or 'none'}" + (f"\nSTALL_WARNING: {rm_t}/8 turns in rm{rm} — exit room or change row!" if rm_t >= 8 else "") + f"\nvisited={sorted(fog.rooms)} sword={int(sw)}\n{fog.render_context_map(rm, recent_rooms)}\nroom={rm} c={kid.get('col')} r={kid.get('row')} hp={state.get('hitp_curr')}\ngrid:\n" + "\n".join(f"r{i}:{r}" for i, r in enumerate(state.get("grid_overlay", []))) + f"\nhistory: {'; '.join(hist[-6:]) or 'none'}"
  for a in range(3):
    try: calls = a + 1; t0 = time.monotonic(); resp = client.decisions.create(model=model, input=prompt, questions={"goal": {"type": "choice", "instructions": _INST, "criteria": dict(goals)}}); break
    except Exception as e: (time.sleep(0.5) if a < 2 else (_ for _ in ()).throw(e))
  lat, ans = (time.monotonic() - t0) * 1000.0, (getattr(resp, "answers", None) or resp["answers"])["goal"]
  ch, conf, probs = str(ans["choice"] if isinstance(ans, Mapping) else ans.choice), float(ans["confidence"] if isinstance(ans, Mapping) else ans.confidence), (ans.get("probabilities", {}) if isinstance(ans, Mapping) else getattr(ans, "probabilities", {})) or {}
  return (ch, conf, lat, calls) if ch in goals else (*max(((str(k), float(v)) for k, v in probs.items() if str(k) in goals), key=lambda x: x[1], default=(next(iter(goals)), 1.0)), lat, calls)

def _exec_step(bridge: Any, skill: str, kw: Mapping[str, Any], state: Mapping[str, Any], fog: SimpleFogMap | None = None) -> tuple[str, bool]:
  kid, g, rm = state.get("kid", {}), state.get("guard", {}), int(state.get("drawn_room", 0) or 0)
  if kid.get("sword") == 2 and skill != "fight_guard" and not (g.get("alive") and int(g.get("room", 0) or 0) == rm and g.get("row") == kid.get("row")): bridge.send_macro("sheathe")
  if skill == "pickup": res = bridge.send_macro("pickup"); time.sleep(1.55); return (f"picked_up:{res.get('status', 'ok')}" if isinstance(res, Mapping) else "picked_up"), bool(isinstance(res, Mapping) and res.get("room_changed"))
  if skill == "enter_exit_door":
    if kid.get("col") != (col := int(kw.get("col", kid.get("col", 0)))) and isinstance(res := bridge.send_skill("walk_to", col=col), Mapping) and res.get("status") not in ("ok", "reached", None) and abs(int(bridge.get_state().get("kid", {}).get("col", col)) - col) > 1: return f"{res.get('status')}:{res.get('reason')}", bool(res.get("room_changed"))
    bridge.send_events([{"key": "UP", "down": True}, {"sleep": 0.25}, {"key": "UP", "down": False}]); time.sleep(2.4); bridge.send_events([{"key": "SPACE", "down": True}, {"sleep": 0.10}, {"key": "SPACE", "down": False}]); time.sleep(0.8); return "entered_exit_door", False
  if skill == "standing_jump" and 0 <= (row := int(kid.get("row", 0))) < len(grid := state.get("grid", [])) and 0 <= (col := int(kid.get("col", 0))) + (dc := 1 if (d := kw.get("dir", "R")) == "R" else -1) < 10 and str(grid[row])[col + dc] == "L":
    kx, key, mac = int(kid.get("x", 0) or 0), ("RIGHT" if d == "R" else "LEFT"), ("step_right" if d == "R" else "step_left")
    for _ in range(3):
      if (kid.get("dir") == d and (((kx - 58) % 14 >= 8) if d == "R" else ((kx - 58) % 14 <= 5))) or not ((nk := (bridge.send_macro(mac), time.sleep(0.35), bridge.get_state().get("kid", {}))[2]).get("col") == col and nk.get("row") == row and nk.get("alive", True)): break
      kid, kx = nk, int(nk.get("x", kx) or kx)
    bridge.send_events([{"key": "UP", "down": True}, {"sleep": 0.05}, {"key": key, "down": True}, {"sleep": 0.45}, {"key": key, "down": False}, {"key": "UP", "down": False}]); time.sleep(0.9); return "ok:jumped", False
  if skill == "safe_hang_drop":
    grid, blw, row, col, kx, d = state.get("grid", []), str(state.get("below_top_row", "")), int(kid.get("row", 0)), int(kid.get("col", 0)), int(kid.get("x", 0) or 0), kw.get("dir", "R"); dc, key = (-1, "LEFT") if d == "L" else (1, "RIGHT"); pc = col + dc
    at_edge, down_vis = (col >= 8 and kx < 100) or (col <= 1 and kx >= 140), (fog is not None and int(state.get("room_links", {}).get("down", 0) or 0) in fog.rooms)
    vis_1s = (row in (0, 1) and 0 <= col < 10 and 0 <= pc < 10 and row + 1 < len(grid) and str(grid[row])[pc] == "_" and str(grid[row + 1])[pc] not in ("_", "s", "L", "W", "G") and not (0 <= pc + dc < 10 and str(grid[row])[pc + dc] == "_" and str(grid[row + 1])[pc + dc] in ("_", "s")) and (kid.get("dir") == d or not (0 <= col - dc < 10 and str(grid[row])[col - dc] == "_"))) or (row == 2 and down_vis and 0 <= pc < len(blw) and blw[pc] in (_LEDGE - {"L"}))
    if at_edge or vis_1s: bridge.send_events([{"key": key, "down": True}, {"sleep": 0.95 if at_edge else (0.65 if kid.get("dir") == d else 0.85)}, {"key": key, "down": False}]); time.sleep(0.85); return "ok:step_drop", False
  if skill == "walk_to" and kid.get("col") in (-1, 10) and kw.get("col") == kid.get("col"): k = "LEFT" if kw["col"] == -1 else "RIGHT"; bridge.send_events([{"key": k, "down": True}, {"sleep": 0.35}, {"key": k, "down": False}]); time.sleep(0.3); return "reached:room_edge_step", False
  res = bridge.send_skill(skill, **dict(kw)); return (f"{res.get('status')}:{res.get('reason')}" if isinstance(res, Mapping) else str(res)), bool(isinstance(res, Mapping) and res.get("room_changed"))
def _exec(bridge: Any, skill: str, kw: Mapping[str, Any], state: Mapping[str, Any], fog: SimpleFogMap | None = None) -> str: return _exec_step(bridge, skill, kw, state, fog)[0]
_gsig = lambda st: (tuple((g.get("row"), g.get("col"), bool(g.get("is_open"))) for g in st.get("gates", [])), str(st.get("left_edge_col", "")), str(st.get("right_edge_col", "")))
def _settle_fall(bridge: Any, st: Mapping[str, Any]) -> Mapping[str, Any]:
  for _ in range(5):
    ks, gs = st.get("kid", {}), st.get("grid", []); kr, kc = ks.get("row"), ks.get("col")
    if not ks.get("alive", True) or (kr in (0, 1, 2) and not (isinstance(kr, int) and isinstance(kc, int) and 0 <= kr < len(gs) and 0 <= kc < len(str(gs[kr])) and str(gs[kr])[kc] == "_" and (ks.get("action") in (3, 4) or int(ks.get("fall_y", 0) or 0) != 0))): break
    time.sleep(0.35); st = bridge.get_state()
  return st
def _apply_uturn_mask(goals: dict[str, str], state: Mapping[str, Any], fog: SimpleFogMap, entered_from: int | None) -> dict[str, str]:
  if entered_from is None or entered_from == int(state.get("drawn_room", 0) or 0): return goals
  uturn = {f"GO_{d.upper()}" for d in _DIRS if int(state.get("room_links", {}).get(d, 0) or 0) == entered_from}
  if not (uturn & set(goals)) or ((rec := fog.recommended_exit_dir(state, entered_from)) and f"GO_{rec}" in uturn): return goals
  exits, has_act = [g for g in goals if g.startswith("GO_")], any(g in goals for g in ("PRESS_BUTTON", "PICKUP_SWORD", "FIGHT_GUARD", "ENTER_EXIT_DOOR", "DRINK_POTION"))
  return goals if (len(exits) <= 1 and not has_act) else ({k: v for k, v in goals.items() if k not in uturn} or goals)
def run_episode(bridge: Any, client: Any | None = None, model: str = "gemini-decision-1", max_turns: int = 180, video_out: str | Path = "", map_out: str | Path = "", max_steps: int | None = None, memory_path: str | Path = "") -> dict[str, Any]:
  """Runs a closed-loop episode until level clear or ``max_steps``, with optional persistent map memory."""
  if client is None: load_dotenv(dotenv_path=p if (p := Path(__file__).resolve().parents[2] / ".env").is_file() else None); key = os.environ.get("GEMINI_API_KEY", ""); client = genai.Client(api_key=key, http_options={"api_version": "v1beta"}) if key else (_ for _ in ()).throw(RuntimeError("GEMINI_API_KEY is not set in environment or .env."))
  limit, ep_t0, st = (max_steps if max_steps is not None else max_turns), time.monotonic(), bridge.get_state(); start_lvl, sw0 = int(st.get("level", 1)), int(bool(st.get("have_sword", 0))); sw1, fog, vis, hist, lats, deaths, guards, motor_steps, api_calls, clr, p_rm, p_sw, p_g, l_lnch, l_walk, pp_rm, entered_from, tr, rec_rm, pp_t, rm_t, blk, blk_g = sw0, (SimpleFogMap.load(memory_path) if memory_path else SimpleFogMap()), set(), [], [], 0, 0, 0, 0, False, None, None, None, None, None, None, None, [], [], 0, 0, {}, set()
  with (tempfile.TemporaryDirectory() if video_out else nullcontext()) as td, (BackgroundFrameRecorder(getattr(bridge, "base_url", "http://192.168.86.57:8765"), td) if video_out else nullcontext()) as rec:
    while motor_steps < limit and not clr:
      st = _settle_fall(bridge, st); sw1, rm, kid, clr = int(bool(st.get("have_sword", sw1))), int(st.get("drawn_room", 0) or 0), st.get("kid", {}), int(st.get("level", start_lvl)) > start_lvl
      if clr: break
      if not kid.get("alive", True):
        deaths += 1; fog.observe(st, died=True); blk.clear(); blk_g.clear(); g = st.get("guard", {}); (fog.fatal_pits.add(l_lnch) if l_lnch and l_lnch[2].startswith("safe_hang_drop") and not (g.get("alive") and int(g.get("room", 0) or 0) == rm and g.get("row") == kid.get("row")) else None); (fog.save(memory_path) if memory_path else None); l_lnch = l_walk = pp_rm = p_rm = entered_from = None; pp_t = 0; tr.clear(); rec_rm.clear(); time.sleep(1.2); bridge.send_macro("restart_level"); time.sleep(0.8); st = bridge.get_state(); fog.reset_dynamic_state(); hist.append(f"rm{rm}:died"); continue
      is_new, sw_chg = (rm > 0 and rm not in vis), (p_sw is not None and sw1 != p_sw); entered_from = None if sw_chg else (p_rm if p_rm is not None and rm != p_rm else entered_from); (vis.add(rm) if rm > 0 else None); (rec_rm.append(rm) if rm > 0 and (not rec_rm or rec_rm[-1] != rm) else None)
      if sw_chg or is_new: tr, pp_t, pp_rm = ([rm] if rm > 0 else []), 0, None
      elif rm > 0 and (not tr or rm != tr[-1]): tr.append(rm); pp_t, pp_rm = (4, rm) if len(tr) >= 4 and tr[-4] == tr[-2] and tr[-3] == tr[-1] and tr[-4] != tr[-3] else ((0, None) if pp_rm is not None and rm != pp_rm else (pp_t, pp_rm))
      fog.observe(st); gsig = _gsig(st); (fog.blocked_exits.difference_update({x for x in fog.blocked_exits if x[0] == rm}), blk.clear(), blk_g.clear()) if p_g is not None and gsig != p_g and rm == p_rm else None; rm_t, p_rm, p_sw, p_g, pos = (rm_t + 1 if rm == p_rm else 1), rm, sw1, gsig, (rm, int(kid.get("row", 0)), int(kid.get("col", 0)))
      if not (orig_goals := available_goals(st, fog) or (fog.blocked_exits.difference_update({x for x in fog.blocked_exits if x[0] == rm}) or blk.clear() or blk_g.clear() or available_goals(st, fog))): break
      goals = ({g: d for g, d in orig_goals.items() if (rm, g) not in blk_g and (lambda sk, kw: (sk, tuple(sorted(kw.items()))) not in blk.get(pos, ()))(*next_step(st, g, fog))} if (pos in blk or any(x[0] == rm for x in blk_g)) else orig_goals) or (blk.pop(pos, None), blk_g.difference_update({x for x in blk_g if x[0] == rm}), orig_goals)[2]
      goals = _apply_uturn_mask(goals, st, fog, entered_from)
      if pp_t > 0 and len(tr) >= 2 and rm == tr[-1]: pp_u = {f"GO_{d.upper()}" for d in _DIRS if int(st.get("room_links", {}).get(d, 0) or 0) == tr[-2]}; goals = {k: v for k, v in goals.items() if k not in pp_u} or {k: v for k, v in orig_goals.items() if k not in pp_u} or goals
      if rec_rm.count(rm) >= 2 and not any(g in goals for g in ("PRESS_BUTTON", "PICKUP_SWORD", "FIGHT_GUARD", "ENTER_EXIT_DOOR", "DRINK_POTION")) and (rec_dir := fog.recommended_exit_dir(st, entered_from)) and f"GO_{rec_dir}" in goals: goals = {f"GO_{rec_dir}": goals[f"GO_{rec_dir}"]}
      goal, conf, lat, calls = _decide(client, model, st, goals, fog, hist, rm_t, entered_from, rec_rm); (rec.set_hud(goal.replace("_", " ")) if rec is not None else None); api_calls += calls; (lats.append(lat) if calls else None); commit_rm, commit_sw, noop_streak = rm, sw1, 0
      for step_i in range(min(12, limit - motor_steps)):
        if step_i > 0:
          st = _settle_fall(bridge, st); clr = int(st.get("level", start_lvl)) > start_lvl
          if clr or not st.get("kid", {}).get("alive", True) or int(st.get("drawn_room", 0) or 0) != commit_rm or int(bool(st.get("have_sword", sw1))) != commit_sw: break
          fog.observe(st); gsig = _gsig(st); (fog.blocked_exits.difference_update({x for x in fog.blocked_exits if x[0] == commit_rm}), blk.clear(), blk_g.clear()) if p_g is not None and gsig != p_g else None; p_g = gsig
          if (goal != "FLEE_GUARD" and "FLEE_GUARD" in (cg := available_goals(st, fog))) or goal not in cg: break
        ck = st.get("kid", {}); pos, pre_x = (commit_rm, int(ck.get("row", 0)), int(ck.get("col", 0))), int(ck.get("x", 0)); skill, kw = next_step(st, goal, fog)
        if step_i > 0 and (skill, tuple(sorted(kw.items()))) in blk.get(pos, ()): blk_g.add((commit_rm, goal)); break
        l_lnch, wc = (commit_rm, pos[1], f"{skill}_{kw['dir']}" if "dir" in kw else skill), (kw.get("col") if skill == "walk_to" and kw.get("col") not in (-1, 10) else None)
        if wc is not None and l_walk == (commit_rm, pos[1], int(wc)) and abs(int(wc) - pos[2]) == 1: wd, mac = (("L", "step_left") if int(wc) < pos[2] else ("R", "step_right")); (bridge.send_macro(mac), time.sleep(0.35)) if ck.get("dir") != wd else None; res = bridge.send_macro(mac); time.sleep(0.35); status, rm_chg, l_walk = (f"macro:{res.get('status', 'ok')}" if isinstance(res, Mapping) else "macro:step"), bool(isinstance(res, Mapping) and res.get("room_changed")), None
        else: status, rm_chg = _exec_step(bridge, skill, kw, st, fog); l_walk = (commit_rm, pos[1], int(wc)) if wc is not None else None
        motor_steps += 1; guards += int(status == "ok:guard_defeated"); logging.info("Step %d (api=%d) rm=%d c=%d r=%d -> %s/%s (%.3f, %.1fms) => %s", motor_steps, api_calls, commit_rm, pos[2], pos[1], goal, skill, conf, lat, status)
        ed = "left" if (kw.get("col") == -1 or pos[2] == 0) else "right"; es = str(st.get(f"{ed}_edge_col", "")); ((fog.blocked_exits.add((commit_rm, pos[1], ed)), fog.pressed_buttons.difference_update({b for b in fog.pressed_buttons if b[0] == commit_rm}), fog.noop_buttons.difference_update({b for b in fog.noop_buttons if b[0] == commit_rm})) if ((status == "stopped:wall_blocked" and skill == "walk_to" and kw.get("col") in (-1, 10) and (not es or (pos[1] < len(es) and es[pos[1]] in ("G", "W")))) or (status == "failed:no_climbable_ledge" and skill == "climb_ledge" and pos[2] in (0, 9) and ((pos[2] == 0 and kw.get("dir") == "L") or (pos[2] == 9 and kw.get("dir") == "R")))) else None)
        post, grid = bridge.get_state(), st.get("grid", []); (time.sleep(0.6), post := bridge.get_state()) if skill == "walk_to" and isinstance(kw.get("col"), int) and int(post.get("drawn_room", commit_rm) or commit_rm) == commit_rm and int(post.get("kid", {}).get("row", 0)) == pos[1] and pos[1] < len(grid) and 0 <= kw["col"] < 10 and str(grid[pos[1]])[kw["col"]] == "L" else None
        (time.sleep(0.18), post := bridge.get_state()) if int(post.get("level", start_lvl)) <= start_lvl and (rm_chg or int(post.get("drawn_room", commit_rm) or commit_rm) != commit_rm) else None
        (time.sleep(1.6), post := bridge.get_state()) if goal == "PICKUP_SWORD" and not int(post.get("have_sword", sw1)) and _tiles(st, "S") and not _tiles(post, "S") else None
        if int(post.get("level", start_lvl)) > start_lvl: sw1, clr, st = int(bool(post.get("have_sword", sw1))), True, post; break
        sw1, pk = int(bool(post.get("have_sword", sw1))), post.get("kid", {}); ppos = (int(post.get("drawn_room", commit_rm) or commit_rm), int(pk.get("row", 0)), int(pk.get("col", 0))); (vis.add(ppos[0]) if ppos[0] > 0 else None); on_btn = ppos[0] == commit_rm and 0 <= ppos[1] < len(grid) and 0 <= ppos[2] < len(str(grid[ppos[1]])) and str(grid[ppos[1]])[ppos[2]] == "B"
        hist.append(f"rm{commit_rm} c{pos[2]}r{pos[1]}:{f'approach_{goal}' if skill == 'walk_to' and ((goal == 'PRESS_BUTTON' and not on_btn) or goal in ('PICKUP_SWORD', 'ENTER_EXIT_DOOR')) else goal}:{skill}->{status}"); low = status.lower(); failed = low.startswith(("failed:", "timeout", "skipped:")) or any(t in low for t in ("climbed=false", "max_retries", "wall_blocked", "did_not_drop", "timeout")); noop = failed or (skill == "fight_guard" and status == "stopped:pit_in_front") or (skill not in ("walk_to", "fight_guard", "pickup", "enter_exit_door", "drink_potion") and ppos == pos) or (skill not in ("fight_guard", "pickup", "drink_potion") and abs(int(pk.get("x", 0)) - pre_x) <= 4 and ppos == pos)
        if goal == "PRESS_BUTTON" and on_btn and (not failed or ppos != pos):
          pg = post.get("gates", []); ex_g = [g for g in pg if g.get("type") == "exit_door"]; pre_o = {(g.get("row"), g.get("col")) for g in st.get("gates", []) if g.get("is_open")}; in_cl = any(not g.get("is_open") for g in pg if g.get("type") != "exit_door") or (bool(ex_g) and not any(g.get("is_open") for g in ex_g)); op = any(g.get("is_open") and (g.get("row"), g.get("col")) not in pre_o for g in pg) or any(b == "G" and a != "G" for ek in ("left_edge_col", "right_edge_col") for b, a in zip(str(st.get(ek, "")), str(post.get(ek, ""))))
          fog.record_button_pressed(commit_rm, ppos[1], ppos[2], opened_gate=op or (status != "reached:already_at_col" and not in_cl)); (fog.blocked_exits.clear() if op or status != "reached:already_at_col" else None); (blk.setdefault(pos, set()).add((skill, tuple(sorted(kw.items())))) if status == "reached:already_at_col" else blk.clear()); st = post; break
        (blk.clear(), blk_g.clear()) if ppos[0] != commit_rm and not failed else (blk.setdefault(pos, set()).add((skill, tuple(sorted(kw.items())))) if noop else None); noop_streak, st = (noop_streak + 1 if noop else 0), post
        if not pk.get("alive", True) or ppos[0] != commit_rm or sw1 != commit_sw or status == "ok:guard_defeated" or (goal == "FIGHT_GUARD" and not post.get("guard", {}).get("alive", False)) or noop_streak >= 2: break
      if pp_t > 0: pp_t -= 1; tr, pp_rm = (([rm] if rm > 0 else []), None) if pp_t == 0 else (tr, pp_rm)
    finalize_video(rec, td, video_out, cleared=clr) if video_out and rec is not None else None
  (fog.save(memory_path) if memory_path else None); (fog.save(map_out) if map_out else None); return {"model": model, "start_level": start_lvl, "have_sword_start": sw0, "have_sword_end": sw1, "turns": motor_steps, "motor_steps": motor_steps, "api_calls": api_calls, "wall_sec": round(time.monotonic() - ep_t0, 2), "visited_rooms": sorted(vis or fog.rooms), "guards_defeated": guards, "deaths": deaths, "cleared": clr, "p50_latency_ms": round(_pct(lats, 50.0), 1), "p95_latency_ms": round(_pct(lats, 95.0), 1)}
def main(argv: Sequence[str]) -> None:
  """Abseil CLI entrypoint for running ``simple_agent``."""
  if len(argv) > 1: raise app.UsageError(f"Unexpected arguments: {argv[1:]}")
  f = flags.FLAGS; print(json.dumps(run_episode(PiBridgeClient(base_url=f.bridge_url, timeout_s=35.0), model=f.model, max_turns=(f.max_steps if f.max_steps > 0 else f.max_turns), video_out=f.video_out, map_out=f.map_out, memory_path=f.memory_path)))
if __name__ == "__main__":
  [flags.DEFINE_string(n, df, hp) for n, df, hp in (("bridge_url", "http://192.168.86.57:8765", "Pi bridge URL."), ("model", "gemini-decision-1", "Decisions model."), ("video_out", "", "WebM path."), ("map_out", "", "Map JSON path."), ("memory_path", "", "Persistent fog-of-war memory JSON path."))]; flags.DEFINE_integer("max_turns", 180, "Max turns.", lower_bound=1); flags.DEFINE_integer("max_steps", 0, "Max motor steps (overrides max_turns if > 0).", lower_bound=0); app.run(main)
