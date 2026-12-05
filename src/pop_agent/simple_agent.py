"""Simplified fog-of-war + intra-room Dijkstra + Gemini Decisions PoP agent."""
from collections import deque; from collections.abc import Callable, Mapping, Sequence; from contextlib import nullcontext; import heapq, inspect, itertools, json, os, tempfile, time
from pathlib import Path; from typing import Any; from absl import app, flags, logging; from dotenv import load_dotenv
from pop_agent.distill_features import TraceLogger, extract_candidate_features, extract_grid_tensor
from pop_agent.local_student import LocalStudentPolicy
from pop_agent.pi_client import PiBridgeClient; from pop_agent.recorder import BackgroundFrameRecorder, finalize_video
_DIRS, _LEDGE = ("left", "right", "up", "down"), frozenset(".TPBbLDpSt+HF-~EOc")
_EXITS = (("GO_LEFT", "left"), ("GO_RIGHT", "right"), ("GO_UP", "up"), ("GO_DOWN", "down"))
_INST = "Select the best room goal from fog_of_war, target_exit_dir, and history. Pick up S unarmed, drink H/+ when available, press B for gates/exit_doors, fight guards only armed, enter open exit_door."
_tiles = lambda st, cs: [(r, c) for r, rw in enumerate(st.get("grid", [])) for c, ch in enumerate(str(rw)) if ch in cs]
_guard_live = lambda g: bool(g.get("alive", False)) and (g.get("row") is None or 0 <= int(g.get("row", -1)) < 3) and (int(g.get("hp", 1) or 0) > 0 or int(g.get("charid", 0) or 0) == 4)
_pct = lambda vs, p: (lambda s, i: s[int(i)] * (1 - (i - int(i))) + s[min(int(i) + 1, len(s) - 1)] * (i - int(i)))(sorted(vs), (len(vs) - 1) * p / 100.0) if vs else 0.0
class SimpleFogMap:
  """Zero-spoiler fog-of-war map populated strictly from live ``/state`` observations."""

  def __init__(self) -> None:
    """Initializes an empty fog-of-war room graph."""
    self.rooms: dict[int, dict[str, Any]] = {}
    self.visit_counts: dict[int, int] = {}
    self.pressed_buttons: set[tuple[int, int, int]] = set()
    self.noop_buttons: set[tuple[int, int, int]] = set()
    self.blocked_exits: set[tuple[int, int, str]] = set()
    self.fatal_pits: set[tuple[int, int, str]] = set()
    self.transitions: dict[tuple[int, int, str], dict[str, Any]] = {}
    self.button_gate_links: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    self.failed_goals: dict[tuple[int, int, str], int] = {}
    self.ignored_exit_rooms: set[int] = set()
    self.button_pressed_after_exit: bool = False

  def record_transition(self, src_rm: int, src_row: int, direction: str, dst_rm: int = 0, dst_row: int = 0, ok: bool = True, died: bool = False, entry_hazard: bool = False) -> None:
    """Records empirical room-to-room transition outcomes and hazards."""
    if src_rm <= 0 or direction not in _DIRS:
      return
    key = (int(src_rm), int(src_row), str(direction))
    rec = self.transitions.setdefault(key, {"dst_rm": 0, "dst_row": 0, "ok": 0, "fail": 0, "deaths": 0, "entry_hazard": False})
    if dst_rm > 0:
      rec["dst_rm"] = int(dst_rm)
      rec["dst_row"] = int(dst_row)
    if ok:
      rec["ok"] = int(rec.get("ok", 0) or 0) + 1
    else:
      rec["fail"] = int(rec.get("fail", 0) or 0) + 1
    if died:
      rec["deaths"] = int(rec.get("deaths", 0) or 0) + 1
    if entry_hazard:
      rec["entry_hazard"] = True

  def record_button_gate_link(self, button_rc: tuple[int, int, int], gate_rc: tuple[int, int, int]) -> None:
    """Records an observed causal link from a button press to an opened gate/door."""
    b_key = (int(button_rc[0]), int(button_rc[1]), int(button_rc[2]))
    g_val = (int(gate_rc[0]), int(gate_rc[1]), int(gate_rc[2]))
    if b_key[0] <= 0 or g_val[0] <= 0:
      return
    links = self.button_gate_links.setdefault(b_key, [])
    if g_val not in links:
      links.append(g_val)

  def record_failed_goal(self, room: int, row: int, goal: str) -> None:
    """Increments persistent failure counter for ``(room, row, goal)``."""
    if room > 0 and goal:
      key = (int(room), int(row), str(goal))
      self.failed_goals[key] = self.failed_goals.get(key, 0) + 1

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
    new_grid = [str(r) for r in state.get("grid", [])]
    old_grid = e.get("grid", ())
    if old_grid and len(old_grid) == len(new_grid):
      new_grid = ["".join("L" if oc == "L" and nc == "_" else nc for oc, nc in zip(orow, nrow)) for orow, nrow in zip(old_grid, new_grid)]
    e.update({"grid": new_grid, "room_links": {d: int(links.get(d, 0) or 0) for d in _DIRS}, "above_bottom_row": str(state.get("above_bottom_row", "")), "below_top_row": str(state.get("below_top_row", "")), "left_edge_col": str(state.get("left_edge_col", "")), "right_edge_col": str(state.get("right_edge_col", "")), "exit_doors": [] if rm in self.ignored_exit_rooms else [(int(x["row"]), int(x["col"]), bool(x.get("is_open"))) for x in gates if x.get("type") == "exit_door"], "non_exit_gates": [(int(x["row"]), int(x["col"]), bool(x.get("is_open"))) for x in gates if x.get("type") != "exit_door"], "swords": [] if state.get("have_sword") else _tiles(state, "S"), "buttons": _tiles(state, "B")}); e["had_sword"] = e.get("had_sword") or list(e["swords"])
    (e.__setitem__("guard_alive", _guard_live(g)), e.__setitem__("guard_rc", (g.get("row"), g.get("col"))), e.__setitem__("had_guard", e.get("had_guard") or e["guard_alive"])) if int(g.get("room", 0) or 0) == rm else None; (e.__setitem__("deaths", int(e.get("deaths", 0)) + 1) if died else None)
    if e.get("exit_doors") and not any(o for _, _, o in e["exit_doors"]):
      self.button_pressed_after_exit = False
  def record_button_pressed(self, room: int, row: int, col: int, opened_gate: bool = True) -> None:
    if room > 0 and row >= 0 and col >= 0: self.pressed_buttons.add((room, row, col)); (self.noop_buttons.discard if opened_gate else self.noop_buttons.add)((room, row, col))
  def reset_dynamic_state(self) -> None: self.pressed_buttons.clear(); self.noop_buttons.clear(); self.blocked_exits.clear(); self.button_pressed_after_exit = False; [e.update({"swords": list(e.get("had_sword", ())), "guard_alive": bool(e.get("had_guard", False))}) for e in self.rooms.values()]
  def open_exit_rows(self, room: int, d: str) -> list[int]:
    """Returns unblocked walkable row indices in ``room`` for ``d``."""
    info = self.rooms.get(room); grid = info.get("grid", []) if info else []
    if d in ("up", "down"):
      ab = str(info.get("above_bottom_row", "")) if info else ""
      if d == "up":
        return [0] if grid and any(grid[0][c] not in ("_", "s", "W", "G") and ((ab[c] in ("_", "L") and any(0 <= c + dx < len(ab) and ab[c + dx] in _LEDGE for dx in (-1, 1))) or (ab[c] in _LEDGE and any(0 <= c + dx < len(ab) and ab[c + dx] in ("_", "L") and grid[0][c + dx] in ("_", "s") for dx in (-1, 1)))) for c in range(min(len(ab), len(grid[0])))) and (room, 0, "up") not in self.blocked_exits else []
      if len(grid) <= 2 or (room, 2, "down") in self.blocked_exits:
        return []
      le_s, re_s = str(info.get("left_edge_col", "")), str(info.get("right_edge_col", ""))
      _ok = lambda r_s, c_i: 0 <= c_i < len(r_s) and r_s[c_i] not in ("_", "s", "W", "G")
      _adj = lambda r_i, c_i: any(_ok(grid[r_i], c_i + dx) for dx in (-1, 1)) or (r_i == 2 and ((c_i == 0 and len(le_s) > 2 and le_s[2] not in ("_", "s", "W", "G")) or (c_i == 9 and len(re_s) > 2 and re_s[2] not in ("_", "s", "W", "G"))))
      return [2] if any(grid[2][c] in ("_", "L") and (_adj(2, c) or (c < len(grid[1]) and grid[1][c] == "_" and _adj(1, c)) or (c < len(grid[0]) and c < len(grid[1]) and grid[0][c] == "_" and grid[1][c] == "_" and _adj(0, c))) for c in range(len(grid[2]))) else []
    if not grid: return [] if any((room, r, d) in self.blocked_exits for r in range(3)) else [0]
    edge, idx, reach = str(info.get(f"{d}_edge_col", "")), (0 if d == "left" else 9), (lambda rs: next((ch != "W" for ch in (rs if d == "left" else reversed(rs)) if ch != "_"), False))
    open_g = {(int(gr), int(gc)) for gr, gc, o in info.get("non_exit_gates", ()) if o}
    dst_inf = self.rooms.get(int(info.get("room_links", {}).get(d, 0) or 0))
    dg = dst_inf.get("grid", ()) if dst_inf else ()
    def _border_gap_ok(r: int, rs: str) -> bool:
      if len(rs) <= idx or rs[idx] not in ("_", "s") or (len(edge) > r and edge[r] not in ("_", "s")):
        return True
      if r >= len(dg) or len(dg[r]) < 10:
        return False
      c1, c2 = (8, 7) if d == "left" else (1, 2)
      s1, s2 = (1, 2) if d == "left" else (8, 7)
      dst_ok = dg[r][c1] not in ("_", "s", "W", "G") or (dg[r][c1] in ("_", "L") and dg[r][c2] not in ("_", "s", "W", "G"))
      src_ok = rs[s1] not in ("_", "s", "W", "G") or (rs[s1] in ("_", "L") and rs[s2] not in ("_", "s", "W", "G"))
      return dst_ok and src_ok
    return [r for r, rs in enumerate(grid) if not (len(edge) > r and (edge[r] in ("G", "W") or (d == "left" and edge[r] == "t"))) and not (d == "right" and len(rs) > 9 and rs[9] == "t") and not (len(rs) > idx and rs[idx] == "G" and (r, idx) not in open_g) and (room, r, d) not in self.blocked_exits and _border_gap_ok(r, rs) and (reach(rs) or (len(edge) > r and edge[r] in _LEDGE and len(rs) > idx and rs[idx] == "_" and r + 1 < len(grid) and len(grid[r + 1]) > idx and grid[r + 1][idx] not in ("_", "W", "s") and (room, r + 1, d) not in self.blocked_exits))]
  def _intra_room_adj_rows(self, room: int, r: int) -> list[int]:
    """Returns intra-room vertically reachable row indices from ``(room, r)``."""
    info = self.rooms.get(room)
    if not info:
      return []
    grid = [str(row_s) for row_s in info.get("grid", ())]
    adj_rows: list[int] = []
    if r in (0, 1) and len(grid) > r + 1:
      row_cur, row_nxt = grid[r], grid[r + 1]
      can_down = r == 1 and 2 in self.open_exit_rows(room, "down")
      if any(
          row_cur[c] in ("_", "L")
          and (row_nxt[c] not in ("_", "s", "W", "G") or (can_down and row_nxt[c] in ("_", "L")))
          for c in range(min(len(row_cur), len(row_nxt)))
      ):
        adj_rows.append(r + 1)
    if r == 0 and len(grid) > 2:
      r0, r1, r2 = grid[0], grid[1], grid[2]
      if any(r0[c] in ("_", "L") and r1[c] == "_" and r2[c] not in ("_", "s", "W", "G") for c in range(min(len(r0), len(r1), len(r2)))):
        adj_rows.append(2)
    if r in (1, 2) and 0 <= r - 1 < len(grid) and len(grid) > r:
      row_up, row_cur = grid[r - 1], grid[r]
      w_up = len(row_up)
      le_s = str(info.get("left_edge_col", ""))
      re_s = str(info.get("right_edge_col", ""))
      border_up = any(
          len(row_up) > ec and len(row_cur) > ec
          and row_up[ec] == "_" and row_cur[ec] not in ("_", "s", "W", "G")
          and len(es_s) > r - 1 and es_s[r - 1] in _LEDGE
          for ec, es_s in ((0, le_s), (9, re_s))
      )
      if border_up or any(
          row_up[c] == "_"
          and any(
              0 <= c + dx < w_up
              and row_up[c + dx] not in ("_", "s", "W", "G")
              and (
                  (c < len(row_cur) and row_cur[c] not in ("_", "s", "W", "G"))
                  or (c + dx < len(row_cur) and row_cur[c + dx] not in ("_", "s", "W", "G"))
              )
              for dx in (-1, 1)
          )
          for c in range(w_up)
      ):
        adj_rows.append(r - 1)
    return adj_rows

  def _bfs_row_paths(
      self,
      room: int,
      avoid_guards: bool,
      start_row: int | None = None,
  ) -> tuple[dict[tuple[int, int], list[tuple[str, int]]], dict[int, list[tuple[str, int]]]]:
    """Computes shortest ``(room, row)`` and room-level inter-room paths via 0-1 BFS."""
    if room not in self.rooms:
      return {}, {}
    g_set = set(self.guard_rooms) if avoid_guards else set()
    seed_rows = [start_row] if start_row is not None and 0 <= start_row < 3 else [0, 1, 2]
    row_paths: dict[tuple[int, int], list[tuple[str, int]]] = {(room, r): [] for r in seed_rows}
    seen_states: dict[tuple[int, int, str], int] = {(room, r, ""): 0 for r in seed_rows}
    q: deque[tuple[int, int, str, list[tuple[str, int]]]] = deque((room, r, "", []) for r in seed_rows)
    while q:
      rm, r, blk_d, path = q.popleft()
      if len(path) > seen_states.get((rm, r, blk_d), 10**9):
        continue
      info = self.rooms[rm]
      grid_rm = [str(row_s) for row_s in info.get("grid", ())]
      if blk_d in ("left", "right") and 0 <= r < len(grid_rm) and "W" in grid_rm[r]:
        r_str = grid_rm[r]
        w_idx = r_str.rfind("W") if blk_d == "left" else r_str.find("W")
        c_lo, c_hi = (w_idx + 1, len(r_str)) if blk_d == "left" else (0, w_idx)
        r_up = grid_rm[r - 1] if r > 0 and r - 1 < len(grid_rm) else ""
        r_dn = grid_rm[r + 1] if r + 1 < len(grid_rm) else ""
        adj_rows = []
        if r in (0, 1) and r_dn and any(r_str[c] in ("_", "L") and r_dn[c] not in ("_", "s", "W", "G") for c in range(c_lo, min(c_hi, len(r_dn)))):
          adj_rows.append(r + 1)
        if r in (1, 2) and r_up and any(r_up[c] == "_" and any(0 <= c + dx < len(r_up) and r_up[c + dx] not in ("_", "s", "W", "G") and ((r_str[c] not in ("_", "s", "W", "G")) or (c + dx < len(r_str) and r_str[c + dx] not in ("_", "s", "W", "G"))) for dx in (-1, 1)) for c in range(c_lo, min(c_hi, len(r_up)))):
          adj_rows.append(r - 1)
      else:
        adj_rows = self._intra_room_adj_rows(rm, r)
      for r2 in adj_rows:
        if (rm, r2) not in row_paths or len(path) < len(row_paths[(rm, r2)]):
          row_paths[(rm, r2)] = path
        if len(path) < seen_states.get((rm, r2, ""), 10**9):
          seen_states[(rm, r2, "")] = len(path)
          q.appendleft((rm, r2, "", path))
      if avoid_guards and rm != room and info.get("guard_alive"):
        continue
      for d in _DIRS:
        if d == blk_d:
          continue
        dst = int(info["room_links"].get(d, 0) or 0)
        if dst not in self.rooms or dst in g_set:
          continue
        open_rows = self.open_exit_rows(rm, d)
        if d in ("left", "right"):
          if r not in open_rows:
            continue
          dst_r = r
        elif d == "up":
          if r != 0 or 0 not in open_rows:
            continue
          dst_r = 2
        else:
          if r != 2 or 2 not in open_rows:
            continue
          dst_r = 0
        next_path = path + [(d, dst)]
        dst_grid = [str(row_s) for row_s in self.rooms[dst].get("grid", ())]
        next_blk = d if (d in ("left", "right") and 0 <= dst_r < len(dst_grid) and "W" in dst_grid[dst_r]) else ""
        if (dst, dst_r) not in row_paths or len(next_path) < len(row_paths[(dst, dst_r)]):
          row_paths[(dst, dst_r)] = next_path
        if len(next_path) < seen_states.get((dst, dst_r, next_blk), 10**9) and len(next_path) < seen_states.get((dst, dst_r, ""), 10**9):
          seen_states[(dst, dst_r, next_blk)] = len(next_path)
          q.append((dst, dst_r, next_blk, next_path))
    room_paths: dict[int, list[tuple[str, int]]] = {}
    for (rm, _), p in row_paths.items():
      if rm not in room_paths or len(p) < len(room_paths[rm]):
        room_paths[rm] = p
    return row_paths, room_paths

  def _has_row_landmark(self, room: int, row: int | None, have_sword: bool = True) -> bool:
    """Returns whether visited ``room`` has an actionable landmark (optionally filtered to ``row``)."""
    info = self.rooms.get(room)
    if not info:
      return False
    row_match = (lambda r_val: row is None or int(r_val) == row)
    if not have_sword and any(row_match(sr) for sr, _ in info.get("swords", ())):
      return True
    if any(row_match(dr) for dr, _, _ in info.get("exit_doors", ())):
      return True
    if any(
        row_match(br)
        and (room, int(br), int(bc)) not in self.pressed_buttons
        and (room, int(br), int(bc)) not in self.noop_buttons
        for br, bc in info.get("buttons", ())
    ):
      return True
    gr = (info.get("guard_rc") or (None,))[0]
    if have_sword and info.get("guard_alive") and (row is None or gr is None or int(gr) == row):
      return True
    return False

  def _reachable_visited(
      self,
      room: int,
      avoid_guards: bool = False,
      exclude: int | None = None,
  ) -> tuple[set[tuple[int, int]], bool]:
    """BFS over visited ``self.rooms`` returning reachable ``(rm, row)`` and unvisited frontier flag."""
    if room not in self.rooms or room == exclude:
      return set(), False
    g_set = set(self.guard_rooms) if avoid_guards else set()
    seen: set[tuple[int, int]] = {(room, r) for r in (0, 1, 2)}
    q: deque[tuple[int, int]] = deque(seen)
    hit_unvisited = False
    while q:
      rm, r = q.popleft()
      info = self.rooms[rm]
      for r2 in self._intra_room_adj_rows(rm, r):
        if (rm, r2) not in seen:
          seen.add((rm, r2))
          q.appendleft((rm, r2))
      if avoid_guards and rm != room and info.get("guard_alive"):
        continue
      for d in _DIRS:
        dst = int(info["room_links"].get(d, 0) or 0)
        if dst <= 0 or dst == exclude:
          continue
        open_rows = self.open_exit_rows(rm, d)
        if r not in open_rows:
          continue
        if dst not in self.rooms:
          if dst not in g_set:
            hit_unvisited = True
          continue
        if dst in g_set:
          continue
        dst_r = r if d in ("left", "right") else (2 if d == "up" else 0)
        if (dst, dst_r) not in seen:
          seen.add((dst, dst_r))
          q.append((dst, dst_r))
    return seen, hit_unvisited

  def leads_to_unvisited(self, room: int, exclude: int | None = None) -> bool:
    """Returns whether ``room`` reaches an unvisited frontier in discovered ``SimpleFogMap``."""
    if room <= 0 or room == exclude:
      return False
    if room not in self.rooms:
      return True
    return self._reachable_visited(room, avoid_guards=False, exclude=exclude)[1]

  def leads_to_landmark(self, room: int, have_sword: bool = True, exclude: int | None = None) -> bool:
    """Returns whether ``room`` reaches any actionable landmark in discovered ``SimpleFogMap``."""
    if room not in self.rooms or room == exclude:
      return False
    seen, _ = self._reachable_visited(room, avoid_guards=not have_sword, exclude=exclude)
    return any(self._has_row_landmark(rm, r, have_sword=have_sword) for rm, r in seen)

  def is_known_dead_end(self, room: int, have_sword: bool = True, exclude: int | None = None) -> bool:
    """Returns whether visited ``room`` is a dead end with no landmarks or unvisited frontiers."""
    if room not in self.rooms:
      return False
    if exclude is not None:
      return not self.leads_to_unvisited(room, exclude=exclude) and not self.leads_to_landmark(room, have_sword=have_sword, exclude=exclude)
    if self._has_row_landmark(room, None, have_sword=have_sword):
      return False
    info = self.rooms[room]
    open_nbrs = {
        int(info["room_links"].get(d, 0) or 0)
        for d in _DIRS
        if int(info["room_links"].get(d, 0) or 0) > 0 and self.open_exit_rows(room, d)
    }
    if not open_nbrs:
      return True
    if len(open_nbrs) == 1:
      parent = next(iter(open_nbrs))
      if not self.leads_to_unvisited(room, exclude=parent) and not self.leads_to_landmark(room, have_sword=have_sword, exclude=parent):
        return True
    return not self.leads_to_unvisited(room) and not self.leads_to_landmark(room, have_sword=have_sword)

  def bfs_paths(self, room: int, avoid_guards: bool, start_row: int | None = None) -> dict[int, list[tuple[str, int]]]:
    """Returns shortest inter-room paths from ``room`` (optionally seeded at ``start_row``)."""
    return self._bfs_row_paths(room, avoid_guards, start_row=start_row)[1]

  def recommended_exit_dir(self, state: Mapping[str, Any], entered_from: int | None = None) -> str:
    """Returns ``(room, row)`` BFS exit direction toward sword, exit door, guard, or frontier."""
    room, sword = int(state.get("drawn_room", 0) or 0), bool(state.get("have_sword"))
    if room not in self.rooms:
      return ""
    kr = state.get("kid", {}).get("row")
    start_row = kr if isinstance(kr, int) and 0 <= kr < 3 else None
    g_set = set(self.guard_rooms) if not sword else set()
    row_paths, _ = self._bfs_row_paths(room, not sword, start_row=start_row)
    ordered_rows = sorted(
        row_paths.items(),
        key=lambda x: (
            len(x[1]),
            0 if (start_row is not None and x[0] == (room, start_row)) else 1,
            x[0][0],
            x[0][1],
        ),
    )
    for (rm, r), p in ordered_rows:
      info = self.rooms[rm]
      if not sword and any(sr == r for sr, _ in info.get("swords", ())):
        return p[0][0].upper() if p else ""
      if sword and any(o and dr == r for dr, _, o in info.get("exit_doors", ())):
        return p[0][0].upper() if p else ""
    if sword and self.button_pressed_after_exit:
      for (rm, r), p in ordered_rows:
        if any(dr == r for dr, _, _ in self.rooms[rm].get("exit_doors", ())):
          return p[0][0].upper() if p else ""
    if sword and self.rooms[room].get("exit_doors") and any((room, r, c) not in self.noop_buttons for r, c in self.rooms[room].get("buttons", ())):
      return ""
    if sword:
      for (rm, r), p in ordered_rows:
        info = self.rooms[rm]
        gr = (info.get("guard_rc") or (None,))[0]
        if info.get("guard_alive") and (gr is None or gr == r):
          return p[0][0].upper() if p else ""
    cur = self.rooms[room]
    row_order = [start_row] + [r for r in range(3) if r != start_row] if start_row is not None else [0, 1, 2]
    for d, ek, gc in (("left", "left_edge_col", 0), ("right", "right_edge_col", 9)):
      dst = int(cur["room_links"].get(d, 0) or 0)
      if dst <= 0 or dst in g_set:
        continue
      if not (dst not in self.rooms or (sword and cur.get("buttons") and dst != entered_from)):
        continue
      open_rows = set(self.open_exit_rows(room, d))
      edge_str = str(cur.get(ek, ""))
      if any(
          r in open_rows and (room, r) in row_paths
          and ((r < len(edge_str) and edge_str[r] == "O") or any(gr == r and gc_ == gc and o for gr, gc_, o in cur.get("non_exit_gates", ())))
          for r in row_order
      ):
        return d.upper()
    for (rm, r), p in ordered_rows:
      info = self.rooms[rm]
      for d in _DIRS:
        dst = int(info["room_links"].get(d, 0) or 0)
        if dst > 0 and dst not in self.rooms and dst not in g_set and r in self.open_exit_rows(rm, d):
          return p[0][0].upper() if p else d.upper()
    if self.pressed_buttons:
      for (rm, r), p in ordered_rows:
        info = self.rooms[rm]
        for d, ek, gc in (("left", "left_edge_col", 0), ("right", "right_edge_col", 9)):
          dst = int(info["room_links"].get(d, 0) or 0)
          edge_str = str(info.get(ek, ""))
          if dst > 0 and dst not in g_set and (rm, r, d) not in self.blocked_exits and ((r < len(edge_str) and edge_str[r] == "G") or any(gr == r and gc_ == gc and not o for gr, gc_, o in info.get("non_exit_gates", ()))):
            return p[0][0].upper() if p else d.upper()
    if not self.pressed_buttons:
      has_closed_gate = any(
          ("G" in str(inf.get("left_edge_col", "")) + str(inf.get("right_edge_col", "")))
          or any(not o for _, _, o in inf.get("non_exit_gates", ()))
          for inf in self.rooms.values()
      )
      if has_closed_gate:
        for (rm, r), p in ordered_rows:
          if any(br == r and (rm, br, bc) not in self.noop_buttons for br, bc in self.rooms[rm].get("buttons", ())):
            return p[0][0].upper() if p else ""
    if sword:
      for (rm, r), p in ordered_rows:
        if any(dr == r for dr, _, _ in self.rooms[rm].get("exit_doors", ())):
          return p[0][0].upper() if p else ""
    return ""
  def render_context_map(self, current_room: int, recent_rooms: Sequence[int] = ()) -> str:
    """Renders a compact fog-of-war map and recent room trail for ``gemini-decision-1``."""
    u = "?UNVISITED"; rows = [f"{'*' if rm == current_room else ''}rm{rm}(v={self.visit_counts.get(rm, 0)}){''.join(t for t, c in (('[SWORD]', i.get('swords')), ('[GUARD]', i.get('guard_alive')), ('[EXIT]', i.get('exit_doors')), ('[BTN]', i.get('buttons'))) if c)}:ex[{','.join(f'{d}->{dst if dst in self.rooms else u}' for d, dst in i['room_links'].items() if dst > 0 and self.open_exit_rows(rm, d))}]" for rm, i in sorted(self.rooms.items())]
    return f"recent_rooms: {'->'.join(str(r) for r in recent_rooms[-6:]) or 'none'}\n" + "\n".join(rows)
  def to_dict(self) -> dict[str, Any]:
    """Serializes the discovered fog-of-war map and landmarks to JSON."""
    return {
        "visited_rooms": sorted(self.rooms),
        "visit_counts": {str(k): v for k, v in sorted(self.visit_counts.items())},
        "sword_rooms": self.sword_rooms,
        "exit_rooms": self.exit_rooms,
        "guard_rooms": self.guard_rooms,
        "pressed_buttons": [list(x) for x in sorted(self.pressed_buttons)],
        "noop_buttons": [list(x) for x in sorted(self.noop_buttons)],
        "blocked_exits": [list(x) for x in sorted(self.blocked_exits)],
        "fatal_pits": [list(x) for x in sorted(self.fatal_pits)],
        "transitions": [[rm, row, d, dict(info)] for (rm, row, d), info in sorted(self.transitions.items())],
        "button_gate_links": [[list(b), [list(g) for g in gs]] for b, gs in sorted(self.button_gate_links.items())],
        "failed_goals": [[rm, row, g, cnt] for (rm, row, g), cnt in sorted(self.failed_goals.items())],
        "rooms": {str(rm): {**info, "open_exits": {d: self.open_exit_rows(rm, d) for d in _DIRS if int(info["room_links"].get(d, 0) or 0) > 0}} for rm, info in sorted(self.rooms.items())},
    }
  def save(self, path: str | Path) -> None:
    """Saves discovered static room knowledge and landmarks to JSON."""
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
  @classmethod
  def load(cls, path: str | Path) -> "SimpleFogMap":
    """Loads persisted static room knowledge, resetting transient attempt state."""
    fog = cls()
    if not path or not (p := Path(path)).is_file(): return fog
    d = json.loads(p.read_text(encoding="utf-8")); fog.fatal_pits = {(int(x[0]), int(x[1]), str(x[2])) for x in d.get("fatal_pits", ()) if len(x) == 3}
    for item in d.get("transitions", ()):
      if isinstance(item, (list, tuple)) and len(item) == 4 and isinstance(item[3], Mapping):
        fog.transitions[(int(item[0]), int(item[1]), str(item[2]))] = dict(item[3])
    for item in d.get("button_gate_links", ()):
      if isinstance(item, (list, tuple)) and len(item) == 2 and len(item[0]) == 3:
        fog.button_gate_links[(int(item[0][0]), int(item[0][1]), int(item[0][2]))] = [(int(g[0]), int(g[1]), int(g[2])) for g in item[1] if len(g) == 3]
    for item in d.get("failed_goals", ()):
      if isinstance(item, (list, tuple)) and len(item) == 4:
        fog.failed_goals[(int(item[0]), int(item[1]), str(item[2]))] = int(item[3])
    for k, v in d.get("rooms", {}).items():
      e = dict(v); sw = [tuple(x) for x in (e.get("had_sword") or e.get("swords") or ())]; hg = bool(e.get("had_guard") or e.get("guard_alive"))
      e.update({"grid": [str(r) for r in e.get("grid", ())], "room_links": {str(dk): int(dv or 0) for dk, dv in e.get("room_links", {}).items()}, "exit_doors": [(int(x[0]), int(x[1]), False) for x in e.get("exit_doors", ())], "non_exit_gates": [(int(x[0]), int(x[1]), False) for x in e.get("non_exit_gates", ())], "buttons": [tuple(x) for x in e.get("buttons", ())], "swords": sw, "had_sword": list(sw), "guard_alive": hg, "had_guard": hg, "deaths": int(e.get("deaths", 0))}); fog.rooms[int(k)] = e
    return fog
def _walkable_fn(state: Mapping[str, Any], grc: tuple[int, int] | None) -> Callable[[int, int], bool]:
  grid, below, gates = [str(r) for r in state.get("grid", [])], str(state.get("below_top_row", "")), state.get("gates", [])
  cg, og = {(int(g["row"]), int(g["col"])) for g in gates if g.get("type") != "exit_door" and not g.get("is_open")}, {(int(g["row"]), int(g["col"])) for g in gates if g.get("is_open")}
  return lambda r, c: 0 <= r < len(grid) and 0 <= c < len(grid[r]) and grid[r][c] not in ("_", "s", "W", "M", "t") and (r, c) not in cg and not (grid[r][c] == "G" and (r, c) not in og) and (grc is None or (r, c) != grc) and not (grid[r][c] == "L" and ((r < len(grid) - 1 and c < len(grid[r + 1]) and grid[r + 1][c] in ("_", "s")) or (r == 2 and c < len(below) and below[c] in ("_", "s"))))
def _dijkstra(state: Mapping[str, Any], fog: SimpleFogMap | None) -> tuple[dict[Any, int], dict[Any, tuple[Any, str, Any]], tuple[int, int] | None, tuple[int, int]]:
  kid, grid, g, room = state.get("kid", {}), [str(r) for r in state.get("grid", [])], state.get("guard", {}), int(state.get("drawn_room", 0) or 0)
  kr, kc, kx = kid.get("row"), kid.get("col"), int(kid.get("x", 0) or 0)
  if isinstance(kr, int) and isinstance(kc, int) and 0 <= kr < len(grid) and 0 < kx < 210 and ((kc <= 1 and kx >= 140) or (kc >= 8 and kx < 100) or (0 <= kc < len(grid[kr]) and grid[kr][kc] == "W")): kc = min(10 if kc >= 8 and kx >= 198 else 9, max(-1 if kx < 58 else 0, (kx - 58) // 14))
  if not isinstance(kr, int) or not isinstance(kc, int) or not (0 <= kr < len(grid) and -1 <= kc <= 10): return {}, {}, None, (-1, -1)
  grc = (g["row"], min(9, max(0, (int(g["x"]) - 58) // 14)) if (g["col"] < 0 or g["col"] >= 10) and isinstance(g.get("x"), int) and int(g["x"]) > 0 else g["col"]) if _guard_live(g) and int(g.get("room", 0) or 0) == room and isinstance(g.get("row"), int) and isinstance(g.get("col"), int) else None
  start, walk, links = (kr, kc), _walkable_fn(state, grc), state.get("room_links", {})
  le, re, abv, blw = str(state.get("left_edge_col", "")), str(state.get("right_edge_col", "")), str(state.get("above_bottom_row", "")), str(state.get("below_top_row", ""))
  unarmed_g, blk = (set(fog.guard_rooms) if fog and not state.get("have_sword") else set()), (set(fog.blocked_exits) if fog else set())
  d_info = fog.rooms.get(int(links.get("down", 0) or 0)) if fog else None; d_g = d_info.get("grid", []) if d_info else []; d_r1, d_r2 = (str(d_g[1]) if len(d_g) > 1 else ""), (str(d_g[2]) if len(d_g) > 2 else "")
  feather_active = int(state.get("is_feather_fall", 0) or 0) > 0
  def _dead_row(dst: int, ri: int, d: str, check_alt: bool = True) -> bool:
    if not fog or dst not in fog.rooms or d not in ("left", "right"): return False
    inf = fog.rooms[dst]; dg, ic, stp = inf.get("grid", []), 9 if d == "left" else 0, -1 if d == "left" else 1
    if ri >= len(dg) or ic >= len(dg[ri]): return False
    ab = str(inf.get("above_bottom_row", "")) if ri == 0 and int(inf["room_links"].get("up", 0) or 0) > 0 else ""
    stop = next((c for c in range(ic, -1 if d == "left" else 10, stp) if dg[ri][c] in ("W", "G", "_", "s", "S", "E", "H") or (dg[ri][c] == "F" and not feather_active) or (dg[ri][c] == "B" and (dst, ri, c) not in fog.pressed_buttons) or (ri > 0 and dg[ri - 1][c] == "_") or (c < len(ab) and ab[c] == "_")), -1)
    if not (0 <= stop < 10): return False
    if dg[ri][stop] == "W":
      return ri == 0 or (dg[ri - 1][stop] != "_" and not (0 <= stop - stp < 10 and dg[ri - 1][stop - stp] in ("_", "L") and dg[ri - 1][stop] not in ("_", "s", "W", "G")))
    if dg[ri][stop] != "_" or not all(0 <= stop + k * stp < 10 and dg[ri][stop + k * stp] in ("_", "s") for k in range(4)): return False
    if ri == 2:
      if feather_active and int(inf["room_links"].get("down", 0) or 0) > 0 and not any(0 <= stop + k * stp < 10 and dg[ri][stop + k * stp] == "s" for k in range(4)):
        return False
      return True
    edge_d = str(inf.get(f"{d}_edge_col", ""))
    if stop + 4 * stp in (-1, 10) and 0 <= stop - stp < 10 and dg[ri][stop - stp] == "L" and int(inf["room_links"].get(d, 0) or 0) > 0 and (len(edge_d) <= ri or edge_d[ri] != "W"):
      return False
    if ri + 1 < len(dg) and dg[ri + 1][stop] not in ("_", "s", "W"): return False
    if 0 <= stop + 3 * stp < 10 and ri + 1 < len(dg) and dg[ri + 1][stop + 2 * stp] not in ("_", "s", "W") and dg[ri + 1][stop + 3 * stp] not in ("_", "s", "W"): return False
    # At row 0, a 2-story safe hang-drop to row 2 is traversable if no other row in this room reaches dst cleanly.
    if ri == 0 and len(dg) > 2 and dg[1][stop] == "_" and dg[2][stop] not in ("_", "s", "W", "G"):
      if not check_alt: return False
      alt_ok = any(
          ra != ri and ra in (fog.open_exit_rows(room, d) if room in fog.rooms else range(len(grid)))
          and (room, ra, d) not in blk and not _dead_row(dst, ra, d, check_alt=False)
          and 0 <= (ec := 0 if d == "left" else 9) < len(grid[ra]) and grid[ra][ec] not in ("_", "s", "W", "G")
          for ra in range(len(grid))
      )
      return alt_ok
    return True
  def _up_pocket_dead(land_c: int) -> bool:
    if not fog or (up_rm := int(links.get("up", 0) or 0)) not in fog.rooms: return False
    ui = fog.rooms[up_rm]; ug = [str(row_s) for row_s in ui.get("grid", ())]
    if len(ug) < 3 or not (0 <= land_c < len(ug[2])) or ug[2][land_c] in ("_", "s", "W", "G"): return False
    lo = hi = land_c
    while lo > 0 and ug[2][lo - 1] not in ("_", "s", "W", "G"): lo -= 1
    while hi + 1 < len(ug[2]) and ug[2][hi + 1] not in ("_", "s", "W", "G"): hi += 1
    if any(ug[2][ci] in "BSH+FE" for ci in range(lo, hi + 1)): return False
    if ui.get("guard_alive") and (ui.get("guard_rc") or (None,))[0] == 2: return False
    ule, ure, ulinks = str(ui.get("left_edge_col", "")), str(ui.get("right_edge_col", "")), ui.get("room_links", {})
    if lo == 0 and int(ulinks.get("left", 0) or 0) > 0 and (len(ule) <= 2 or ule[2] not in ("W", "G", "_", "s")): return False
    if hi == 9 and int(ulinks.get("right", 0) or 0) > 0 and (len(ure) <= 2 or ure[2] not in ("W", "G", "_", "s")): return False
    if any((ug[1][ci] == "_" and any(0 <= ci + dx < 10 and ug[1][ci + dx] not in ("_", "s", "W", "G") for dx in (-1, 1))) or (ug[1][ci] in _LEDGE and any(0 <= ci + dx < 10 and ug[1][ci + dx] in ("_", "L") and ug[2][ci + dx] == "_" for dx in (-1, 1))) for ci in range(lo, hi + 1)): return False
    for edge_c, sd in ((lo, -1), (hi, 1)):
      for w in (1, 2, 3):
        lc = edge_c + (w + 1) * sd
        if 0 <= lc < 10 and all(ug[2][edge_c + k * sd] in ("_", "L") for k in range(1, w + 1)) and ug[2][lc] not in ("_", "s", "W", "G"): return False
    return True
  pressed_btns = fog.pressed_buttons if fog is not None else set()
  down_rm = int(links.get("down", 0) or 0)
  shadow_in_room = grc is not None and int(g.get("charid", 0) or 0) == 1
  closed_g_rc = {(int(gt["row"]), int(gt["col"])) for gt in state.get("gates", ()) if gt.get("type") != "exit_door" and not gt.get("is_open")}
  open_g_rc = {(int(gt["row"]), int(gt["col"])) for gt in state.get("gates", ()) if gt.get("is_open")}
  def _blw_segment_btn(col_p: int) -> tuple[bool, bool]:
    if not (0 <= col_p < len(blw)) or blw[col_p] in ("_", "s", "W", "G"):
      return False, False
    lo = hi = col_p
    while lo > 0 and blw[lo - 1] not in ("_", "s", "W", "G"): lo -= 1
    while hi + 1 < len(blw) and blw[hi + 1] not in ("_", "s", "W", "G"): hi += 1
    btns = [bc for bc in range(lo, hi + 1) if blw[bc] == "B"]
    if not btns:
      return False, False
    unpressed = any((down_rm, 0, bc) not in pressed_btns for bc in btns)
    isolated = (lo == 0 or blw[lo - 1] in ("_", "s", "W", "G")) and (hi == len(blw) - 1 or blw[hi + 1] in ("_", "s", "W", "G"))
    return unpressed, (not unpressed and isolated)
  has_any_blw_unpressed = len(grid) > 2 and any(grid[2][hc] == "_" and _blw_segment_btn(hc)[0] for hc in range(len(blw)))
  can_x = lambda ri, d: (dst := int(links.get(d, 0) or 0)) > 0 and dst not in unarmed_g and (room, ri, d) not in blk and not (d == "left" and len(le) > ri and le[ri] == "t") and not (d == "right" and ri < len(grid) and len(grid[ri]) > 9 and grid[ri][9] == "t") and not _dead_row(dst, ri, d)
  e_ok = lambda es, row, req=False: (len(es) > row or not req) if (len(es) <= row or es[row] not in ("_", "s", "W", "G")) else (not req and es[row] == "_" and len(es) > row + 1 and es[row + 1] in (_LEDGE - {"L"}))
  dist: dict[Any, int] = {start: 0}; prev: dict[Any, tuple[Any, str, Any]] = {}; seq, heap = 0, [(0, 0, start)]
  def _tried_exit_with_untried_isolated_row(r_exit: int, ed: str) -> bool:
    if fog is None or ed not in ("left", "right"):
      return False
    dst_rm = int(links.get(ed, 0) or 0)
    if dst_rm <= 0 or dst_rm not in fog.rooms:
      return False
    known_from_dst = (room, r_exit, ed) in fog.transitions or (
        r_exit == start[0]
        and any(
            tk[0] == dst_rm and tv.get("dst_rm") == room and tv.get("dst_row") == r_exit
            for tk, tv in fog.transitions.items()
        )
    )
    if not known_from_dst:
      return False
    dg_dst = fog.rooms[dst_rm].get("grid", ())
    if len(dg_dst) < 3:
      return False
    es = le if ed == "left" else re
    ec = 0 if ed == "left" else 9
    for r_alt in range(len(grid)):
      if r_alt == r_exit or (room, r_alt, ed) in fog.transitions or (room, r_alt, ed) in blk:
        continue
      if len(es) > r_alt and es[r_alt] in ("W", "G", "s", "t"):
        continue
      if len(grid[r_alt]) <= ec or grid[r_alt][ec] in ("_", "s", "W", "G"):
        continue
      lo_r, hi_r = min(r_exit, r_alt), max(r_exit, r_alt)
      if all("_" not in str(dg_dst[rm_i]) and "L" not in str(dg_dst[rm_i]) for rm_i in range(lo_r, hi_r)):
        return True
    return False
  def _rel(u: Any, du: int, v: Any, cost: int, kind: str, pl: Any) -> None:
    nonlocal seq
    extra = 60 if (isinstance(v, str) and v.startswith("GO_") and isinstance(u, tuple) and _tried_exit_with_untried_isolated_row(u[0], v[3:].lower())) else 0
    nc = du + cost + extra + (24 if isinstance(v, tuple) and 0 <= v[0] < len(grid) and 0 <= v[1] < len(grid[v[0]]) and grid[v[0]][v[1]] == "b" else 0)
    if nc < dist.get(v, 10**9): dist[v], prev[v] = nc, (u, kind, pl); seq += 1; heapq.heappush(heap, (nc, seq, v))
  def _jump_ok_and_cost(u_rc: tuple[int, int], lc_i: int, dch_i: str, base_cost: int) -> int | None:
    if grc is not None and grc[0] == u_rc[0] and not walk(u_rc[0], u_rc[1] + (-1 if dch_i == "L" else 1)):
      gd = abs(lc_i - grc[1])
      if not state.get("have_sword") and gd <= 2:
        return None
      if state.get("have_sword"):
        dc_j = -1 if dch_i == "L" else 1
        adj_c = 0 <= lc_i + dc_j < 10 and grid[u_rc[0]][lc_i + dc_j] == "c"
        if gd <= 1:
          return None
        if gd == 2:
          g_dir = str(g.get("dir", ""))
          facing_kid = (grc[1] > lc_i and g_dir == "L") or (grc[1] < lc_i and g_dir == "R")
          gx_i = int(g.get("x", 0) or 0)
          land_edge_x = 58 + lc_i * 14 + (13 if dch_i == "R" else 0)
          if facing_kid and (gx_i <= 0 or abs(gx_i - land_edge_x) <= 24):
            return None
        if gd <= 3:
          return base_cost + 12 + (6 if adj_c else 0)
    return base_cost
  def _relj(u: tuple[int, int], du: int, lc: int, cc: int, ed: str, es: str, cost: int, sk: str, dch: str) -> None:
    if 0 <= lc < 10 and walk(u[0], lc):
      jcost = _jump_ok_and_cost(u, lc, dch, cost)
      if jcost is not None:
        _rel(u, du, (u[0], lc), jcost, "skill", (sk, {"dir": dch}))
    elif lc == cc and can_x(u[0], ed) and e_ok(es, u[0], True):
      _rel(u, du, f"GO_{ed.upper()}", cost, "skill", (sk, {"dir": dch}))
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
      if dc == 1 and 0 <= c < 10 and ((r, c) in closed_g_rc or (grid[r][c] == "G" and (r, c) not in open_g_rc)):
        continue
      if 0 <= c + dc < 10 and walk(r, c + dc): _rel(u, du, (r, c + dc), 1, "walk", None)
      if c == ec and can_x(r, ed) and (e_ok(es, r) or grid[r][ec] == "O") and grid[r][ec] not in ("_", "s", "W", "G"): _rel(u, du, f"GO_{ed.upper()}", 1, "walk_exit", {"col": cc})
      if 0 <= c + dc < 10 and grid[r][c + dc] in ("_", "s", "L", "b") and not (grid[r][c + dc] == "b" and 0 <= c + 3 * dc < 10 and grid[r][c + 3 * dc] in ("_", "s", "L")): _relj(u, du, c + 2 * dc, cc, ed, es, 18 if (0 <= c + 3 * dc < 10 and grid[r][c + 3 * dc] in ("s", "b")) else 4, "standing_jump", dch)
      if 0 <= c + 2 * dc < 10 and grid[r][c + dc] in ("_", "L", "b") and grid[r][c + 2 * dc] in ("_", "L", "b"): _relj(u, du, c + 3 * dc, cc, ed, es, 4, "standing_jump", dch)
      if c == ec - dc and grid[r][ec] in ("_", "L", "b") and can_x(r, ed) and len(es) > r and es[r] in ("_", "L", "b"):
        dst_rm = int(links.get(ed, 0) or 0)
        lc_dst = 8 if ed == "left" else 1
        if fog is not None and dst_rm in fog.rooms:
          dg_dst = fog.rooms[dst_rm].get("grid", ())
          if r < len(dg_dst) and len(dg_dst[r]) == 10 and dg_dst[r][lc_dst] not in ("_", "s", "W", "G"):
            _rel(u, du, f"GO_{ed.upper()}", 6, "skill", ("standing_jump", {"dir": dch}))
      if c == ec and can_x(r, ed) and len(es) > r and es[r] in ("_", "L"):
        dst_rm = int(links.get(ed, 0) or 0)
        if fog is not None and dst_rm in fog.rooms:
          dg_dst = fog.rooms[dst_rm].get("grid", ())
          if r < len(dg_dst) and len(dg_dst[r]) == 10:
            c1, c2 = (8, 7) if ed == "left" else (1, 2)
            if dg_dst[r][c1] not in ("_", "s", "W", "G") or (dg_dst[r][c1] in ("_", "L") and dg_dst[r][c2] not in ("_", "s", "W", "G")):
              _rel(u, du, f"GO_{ed.upper()}", 5, "skill", ("standing_jump", {"dir": dch}))
        elif fog is not None and dst_rm > 0 and dst_rm not in fog.rooms and grid[r][ec] not in ("_", "s", "W", "G") and not (r < 2 and len(es) > r + 1 and es[r + 1] in (_LEDGE - {"L"})) and not (0 <= ec - 2 * dc < 10 and walk(r, ec - dc) and walk(r, ec - 2 * dc)):
          _rel(u, du, f"GO_{ed.upper()}", 10, "skill", ("standing_jump", {"dir": dch}))
      if c == ec - 2 * dc and (walk(r, c) or u == start) and walk(r, c + dc) and grid[r][c + dc] != "c" and walk(r, c + 2 * dc) and grid[r][c + 2 * dc] != "c" and can_x(r, ed) and len(es) > r and es[r] in ("_", "L"):
        dst_rm = int(links.get(ed, 0) or 0)
        if fog is not None and dst_rm in fog.rooms:
          dg_dst = fog.rooms[dst_rm].get("grid", ())
          if r < len(dg_dst) and len(dg_dst[r]) == 10:
            c1, c2, c3 = (8, 7, 6) if ed == "left" else (1, 2, 3)
            if (dg_dst[r][c1] in ("_", "L") and dg_dst[r][c2] not in ("_", "s", "W", "G")) or (dg_dst[r][c1] in ("_", "L") and dg_dst[r][c2] in ("_", "L") and dg_dst[r][c3] not in ("_", "s", "W", "G")):
              _rel(u, du, f"GO_{ed.upper()}", 4, "skill", ("running_jump", {"dir": dch}))
        elif fog is not None and dst_rm > 0 and dst_rm not in fog.rooms and grid[r][ec] not in ("_", "s", "W", "G") and not (r < 2 and len(es) > r + 1 and es[r + 1] in (_LEDGE - {"L"})):
          _rel(u, du, f"GO_{ed.upper()}", 8, "skill", ("running_jump", {"dir": dch}))
      if (walk(r, c) or u == start) and 0 <= c - dc < 10 and walk(r, c - dc):
        has_r3 = 0 <= c - 2 * dc < 10 and walk(r, c - 2 * dc) and all(grid[r][c - k * dc] not in ("O", "G") for k in (0, 1, 2))
        rjc = 8 if ((0 <= (bc := c - 3 * dc) < 10 and grid[r][bc] in ("W", "G")) or (bc in (-1, 10) and len(es_b := le if bc == -1 else re) > r and es_b[r] in ("W", "G", "_", "s"))) else 5
        for w in (2, 3, 4):
          span = [c + k * dc for k in range(1, w + 1)]
          has_m = w in (2, 3) and all(0 <= sc < 10 for sc in span) and any(grid[r][sc] == "M" for sc in span)
          has_b = (w == 4 and any(0 <= c + j * dc < 10 and grid[r][c + j * dc] == "b" for j in (2, 3, 4))) or (w == 3 and all(0 <= sc < 10 for sc in span) and grid[r][c + dc] == "b" and grid[r][c + 3 * dc] in ("_", "s", "L"))
          if (w in (2, 3) or has_b or (w == 4 and has_r3)) and all(0 <= sc < 10 and (grid[r][sc] in ("_", "s", "L", "b") or (has_m and (grid[r][sc] == "M" or walk(r, sc))) or (k > 1 and has_b and walk(r, sc))) for k, sc in enumerate(span, 1)):
            _relj(u, du, c + (w + 1) * dc, cc, ed, es, 8 if (w == 4 and not has_b) else rjc, "running_jump", dch)
            if has_m and r < 2 and 0 <= (lc := c + (w + 1) * dc) < 10 and grid[r][lc] == "_" and walk(r + 1, lc):
              _rel(u, du, (r + 1, lc), rjc, "skill", ("running_jump", {"dir": dch}))
        if r < 2 and 0 <= c + 4 * dc < 10 and all(grid[r][c + k * dc] == "_" for k in (1, 2, 3)) and grid[r + 1][c + dc] == "_" and grid[r + 1][c + 2 * dc] == "_" and walk(r + 1, c + 3 * dc) and walk(r + 1, c + 4 * dc): _rel(u, du, (r + 1, c + 3 * dc), 6, "skill", ("standing_jump", {"dir": dch}))
      if (walk(r, c) or u == start):
        for rb in (2, 3, 4):
          if 0 <= (c_edge := c + rb * dc) < 10 and all(walk(r, c + k * dc) and grid[r][c + k * dc] != "c" for k in range(1, rb + 1)):
            if rb <= 3:
              rw_no_gate = rb >= 2 and all(grid[r][c_edge - k * dc] not in ("O", "G") for k in (0, 1, 2))
              for w in (2, 3, 4):
                span_e = [c_edge + k * dc for k in range(1, w + 1)]
                has_me = w in (2, 3) and all(0 <= sc < 10 for sc in span_e) and any(grid[r][sc] == "M" for sc in span_e)
                if (w == 3 or (w == 4 and rw_no_gate) or has_me) and all(0 <= sc < 10 and (grid[r][sc] in ("_", "s", "L", "b") or (has_me and (grid[r][sc] == "M" or walk(r, sc)))) for sc in span_e):
                  _relj(u, du, c_edge + (w + 1) * dc, cc, ed, es, 8 if w == 4 else 4, "running_jump", dch)
                  if has_me and r < 2 and 0 <= (lc := c_edge + (w + 1) * dc) < 10 and grid[r][lc] == "_" and walk(r + 1, lc):
                    _rel(u, du, (r + 1, lc), 4, "skill", ("running_jump", {"dir": dch}))
            if 0 <= c_edge + dc < 10 and grid[r][c_edge + dc] == "L" and all(0 <= c_edge + (k + 1) * dc < 10 and grid[r][c_edge + (k + 1) * dc] in ("_", "s", "L", "b") for k in range(1, 5)):
              _relj(u, du, c_edge + 6 * dc, cc, ed, es, 4, "running_jump", dch)
      if (walk(r, c) or u == start) and 0 <= c + dc < 10 and walk(r, c + dc) and 0 <= c - 2 * dc < 10 and grid[r][c - 2 * dc] in ("W", "G", "O") and all(0 <= c + (k + 1) * dc < 10 and grid[r][c + (k + 1) * dc] in ("_", "s", "L", "b") for k in range(1, 4)): _relj(u, du, c + 5 * dc, cc, ed, es, 5, "running_jump", dch)
      if (walk(r, c) or u == start) and 0 <= c - dc < 10 and walk(r, c - dc) and 0 <= c + dc < 10 and grid[r][c + dc] == "L" and all(0 <= c + (k + 1) * dc < 10 and grid[r][c + (k + 1) * dc] in ("_", "s", "L", "b") for k in range(1, 5)): _relj(u, du, c + 6 * dc, cc, ed, es, 6, "running_jump", dch)
      if r > 0 and grid[r - 1][c] == "_" and grid[r][c] != "s":
        if 0 <= c + dc < 10 and walk(r - 1, c + dc): _rel(u, du, (r - 1, c + dc), 4, "skill", ("climb_ledge", {"dir": dch}))
        elif c == ec and len(es) > r - 1 and es[r - 1] in _LEDGE and can_x(r - 1, ed): _rel(u, du, f"GO_{ed.upper()}", 4, "skill", ("climb_ledge", {"dir": dch}))
      if r > 0 and 0 <= c - dc < 10 and grid[r - 1][c] in _LEDGE and grid[r - 1][c - dc] == "_" and grid[r][c - dc] == "_" and walk(r - 1, c): _rel(u, du, (r - 1, c), 4, "skill", ("climb_ledge", {"dir": dch}))
      if r == 0 and can_x(0, "up") and len(abv) > c:
        if abv[c] in ("_", "L") and 0 <= c + dc < len(abv) and abv[c + dc] in _LEDGE and not _up_pocket_dead(c + dc): _rel(u, du, "GO_UP", 4, "skill", ("climb_ledge", {"dir": dch}))
        elif abv[c] in _LEDGE and 0 <= c - dc < len(abv) and abv[c - dc] in ("_", "L") and not walk(0, c - dc) and not _up_pocket_dead(c): _rel(u, du, "GO_UP", 4, "skill", ("climb_ledge", {"dir": dch}))
      if 0 <= (pc := c + dc) < 10 and grid[r][pc] == "_" and (feather_active or fog is None or (room, r, f"safe_hang_drop_{dch}") not in fog.fatal_pits):
        if r in (0, 1) and (walk(r + 1, pc) or (bool(state.get("have_sword")) and (r + 1, pc) == grc)): _rel(u, du, (r + 1, pc), 4, "skill", ("safe_hang_drop", {"dir": dch}))
        elif r == 0 and grid[1][pc] == "_" and walk(2, pc): _rel(u, du, (2, pc), 4 if feather_active else 8, "skill", ("safe_hang_drop", {"dir": dch}))
        elif r == 0 and grid[1][pc] == "_" and grid[2][pc] == "_" and walk(2, c): _rel(u, du, (2, c), 10, "skill", ("safe_hang_drop", {"dir": dch}))
        elif r == 1 and grid[2][pc] == "_" and walk(2, c): _rel(u, du, (2, c), 10, "skill", ("safe_hang_drop", {"dir": dch}))
        elif r == 2 and (can_x(2, "down") or (shadow_in_room and down_rm == 0 and (room, 2, "down") not in blk)) and ((feather_active and (len(blw) <= pc or blw[pc] not in ("s", "W", "G"))) or (len(blw) > pc and (blw[pc] in (_LEDGE - {"L"}) or (blw[pc] == "_" and (not (len(d_r1) > pc and d_r1[pc] in ("_", "s")) or (len(d_r2) > pc and d_r2[pc] not in ("_", "s", "W")))))) or (shadow_in_room and not d_r1 and (len(blw) <= pc or blw[pc] == "_"))):
          if len(blw) <= pc or blw[pc] == "_":
            dcost = 4 if feather_active else (14 if (len(d_r1) > pc and d_r1[pc] in ("_", "s")) else 10)
          else:
            unp_b, dead_b = _blw_segment_btn(pc)
            dcost = 1 if unp_b else (20 if dead_b else (12 if has_any_blw_unpressed else 4))
          _rel(u, du, "GO_DOWN", dcost, "skill", ("safe_hang_drop", {"dir": dch}))
        elif r == 1 and grid[2][pc] == "_" and (can_x(2, "down") or (shadow_in_room and down_rm == 0 and (room, 2, "down") not in blk)) and (feather_active or fog is None or (room, 2, f"safe_hang_drop_{dch}") not in fog.fatal_pits) and ((feather_active and (len(blw) <= pc or blw[pc] not in ("s", "W", "G"))) or (grid[2][c] == "_" and len(blw) > c and blw[c] in (_LEDGE - {"L"})) or (len(blw) > pc and (blw[pc] in (_LEDGE - {"L"}) or (blw[pc] == "_" and len(d_r1) > pc and d_r1[pc] not in ("_", "s", "W")))) or (shadow_in_room and not d_r1 and (len(blw) <= pc or blw[pc] == "_"))): _rel(u, du, "GO_DOWN", 4 if feather_active else 14, "skill", ("safe_hang_drop", {"dir": dch}))
    for lc in (c, c - 1, c + 1): (0 <= lc < 10 and grid[r][lc] == "L" and ((r < 2 and walk(r + 1, lc) and _rel(u, du, (r + 1, lc), 6, "loose_drop", {"col": lc})) or (r == 0 and grid[1][lc] == "_" and walk(2, lc) and _rel(u, du, (2, lc), 14, "loose_drop", {"col": lc})) or (r == 2 and can_x(2, "down") and (len(blw) <= lc or blw[lc] != "s") and _rel(u, du, "GO_DOWN", 4, "loose_drop", {"col": lc}))))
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
  closed_g_set = {(room, int(g.get("row", -1)), int(g.get("col", -1))) for g in ng if not g.get("is_open")} | {
      (room, ri, -1 if ek == "left_edge_col" else 9)
      for ek in ("left_edge_col", "right_edge_col")
      for ri, ch in enumerate(str(state.get(ek, "")))
      if ch == "G"
  }
  pr = set(fog.pressed_buttons) if fog else set()
  linked_open_btns = {
      b for b in pr
      if fog and b in fog.button_gate_links
      and any(gk[0] == room for gk in fog.button_gate_links[b])
      and not any(gk in closed_g_set for gk in fog.button_gate_links[b])
  }
  sup = (set(fog.noop_buttons) if fog else set()) | (linked_open_btns if closed or not fog else pr)
  btns = [(r, c) for r, c in _tiles(state, "B") if (r, c) in dist and (room, r, c) not in sup]
  if btns: b = min(btns, key=lambda rc: ((room, rc[0], rc[1]) in pr, rc == start, dist[rc])); out["PRESS_BUTTON"] = (b, f"Press button r={b[0]} c={b[1]}")
  sw = [] if state.get("have_sword") else [rc for rc in _tiles(state, "S") if rc in dist]
  if sw: s = min(sw, key=lambda rc: dist[rc]); out["PICKUP_SWORD"] = (s, f"Standing ON sword at r={s[0]} c={s[1]}: pick up sword NOW!" if dist[s] == 0 else f"Pick up sword r={s[0]} c={s[1]}")
  hp, hpm = int(state.get("hitp_curr", 0) or 0), int(state.get("hitp_max", 0) or 0) or int(state.get("hitp_curr", 0) or 0)
  ff_now = int(state.get("is_feather_fall", 0) or 0)
  if (pots := [(r, c) for r, c in _tiles(state, "H+F") if (r, c) in dist and ((str(state.get("grid", [])[r])[c] == "F" and not ff_now) or str(state.get("grid", [])[r])[c] == "H" or (str(state.get("grid", [])[r])[c] == "+" and hp < hpm and r - start[0] <= 1))]): pt = min(pots, key=lambda rc: (0 if str(state.get("grid", [])[rc[0]])[rc[1]] == "H" else (1 if str(state.get("grid", [])[rc[0]])[rc[1]] == "F" else 2), dist[rc])); out["DRINK_POTION"] = (pt, f"Drink potion r={pt[0]} c={pt[1]}")
  if state.get("have_sword") and grc is not None:
    skel = int(state.get("guard", {}).get("charid", 0) or 0) == 4
    grid_rows = state.get("grid", ())
    gr_r, gr_c = grc
    away = 1 if gr_c >= start[1] else -1
    row_s = str(grid_rows[gr_r]) if 0 <= gr_r < len(grid_rows) else ""
    skel_pit_behind = (
        not skel
        or not row_s
        or any(
            row_s[cc] in ("_", "L")
            for cc in itertools.takewhile(
                lambda c: 0 <= c < len(row_s) and row_s[c] not in ("W", "G", "D"),
                range(gr_c + away, len(row_s) if away == 1 else -1, away),
            )
        )
    )
    if skel_pit_behind or not any(k.startswith("GO_") or k == "ENTER_EXIT_DOOR" for k in out):
      cs = [(gr_r, gc) for gc in (gr_c, gr_c - 1, gr_c + 1) if 0 <= gc < 10 and (gr_r, gc) in dist]
      if cs:
        fg_rc = min(cs, key=lambda rc: (1 if (0 <= rc[1] < len(row_s) and row_s[rc[1]] == "c") else 0, dist[rc]))
        fg_steps = _path(prev, start, fg_rc)
        pit_jump_into_guard = any(
            s[0] == "skill" and s[2][0] in ("standing_jump", "running_jump") and isinstance(s[1], tuple)
            and (abs(s[1][1] - gr_c) <= 1 or (abs(s[1][1] - gr_c) <= 2 and ((0 <= s[1][1] + 1 < len(row_s) and row_s[s[1][1] + 1] == "c") or (0 <= s[1][1] - 1 < len(row_s) and row_s[s[1][1] - 1] == "c"))))
            for s in fg_steps
        )
        if not (pit_jump_into_guard and any(k.startswith("GO_") or k in ("DRINK_POTION", "ENTER_EXIT_DOOR") for k in out)):
          out["FIGHT_GUARD"] = (fg_rc, f"Fight guard r={grc[0]} c={grc[1]}")
    elif gr_r == start[0] and (away_ex := "GO_LEFT" if gr_c >= start[1] else "GO_RIGHT") in out:
      blocked_ex = "GO_RIGHT" if away_ex == "GO_LEFT" else "GO_LEFT"
      out.pop(blocked_ex, None)
  all_d = [] if (fog is not None and room in fog.ignored_exit_rooms) else [g for g in state.get("gates", []) if g.get("type") == "exit_door"]; open_d = [g for g in all_d if g.get("is_open")]
  doors = [] if (fog is not None and room in fog.ignored_exit_rooms) else (sorted([(int(g["row"]), int(g["col"])) for g in open_d if (int(g["row"]), int(g["col"])) in dist], key=lambda rc: (dist[rc], 0 if any(d.get("row") == rc[0] and d.get("col") == rc[1] and d.get("tile_id") == 16 for d in open_d) else 1)) if all_d else sorted([rc for rc in _tiles(state, "E") if rc in dist], key=lambda rc: dist[rc]))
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
  if "DRINK_POTION" in t and (fog is None or fog.failed_goals.get((int(state.get("drawn_room", 0) or 0), start[0], "DRINK_POTION"), 0) < 2): return {"DRINK_POTION": t["DRINK_POTION"][1]}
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
  def _has_chomper(path_steps: Sequence[tuple[Any, ...]]) -> int | None:
    grid_rows = [str(rw) for rw in state.get("grid", ())]
    for idx, s in enumerate(path_steps):
      rc = s[1]
      if isinstance(rc, tuple) and 0 <= rc[0] < len(grid_rows) and 0 <= rc[1] < len(grid_rows[rc[0]]) and grid_rows[rc[0]][rc[1]] == "c":
        return idx
    return None
  if goal == "FIGHT_GUARD" and state.get("have_sword") and grc is not None and grc[0] == start[0] and all(s[0] == "walk" for s in steps):
    c_idx = _has_chomper(steps)
    if c_idx is None:
      return ("fight_guard", {"max_sec": 25.0})
    grid_rows = [str(rw) for rw in state.get("grid", ())]
    end_c = c_idx
    while end_c + 1 < len(steps):
      rc = steps[end_c + 1][1]
      if isinstance(rc, tuple) and 0 <= rc[0] < len(grid_rows) and 0 <= rc[1] < len(grid_rows[rc[0]]) and grid_rows[rc[0]][rc[1]] == "c":
        end_c += 1
      else:
        break
    after_c = steps[end_c + 1][1][1] if end_c + 1 < len(steps) else steps[end_c][1][1]
    return ("walk_to", {"col": after_c})
  while i < len(steps) and steps[i][0] == "walk": i += 1
  if not steps or i == len(steps):
    col = start[1] if not steps else steps[i - 1][1][1]
    c_idx = _has_chomper(steps) if goal == "FIGHT_GUARD" else None
    if c_idx is not None:
      return ("walk_to", {"col": steps[c_idx + 1][1][1] if c_idx + 1 < len(steps) else col})
    return ("pickup", {}) if goal == "PICKUP_SWORD" and not steps else (("drink_potion", {"col": col}) if goal == "DRINK_POTION" else (("enter_exit_door", {"col": col}) if goal == "ENTER_EXIT_DOOR" else (("fight_guard", {"max_sec": 25.0}) if goal == "FIGHT_GUARD" else ("walk_to", {"col": col}))))
  if i > 0: return ("walk_to", dict(steps[i][2])) if steps[i][0] == "walk_exit" else ("walk_to", {"col": steps[i - 1][1][1]})
  return ("walk_to", dict(steps[0][2])) if steps[0][0] in ("walk_exit", "loose_drop") else (steps[0][2][0], dict(steps[0][2][1]))
def _decide(client: Any, model: str, state: Mapping[str, Any], goals: Mapping[str, str], fog: SimpleFogMap, hist: Sequence[str], rm_t: int = 0, entered_from: int | None = None, recent_rooms: Sequence[int] = (), probs_out: dict[str, float] | None = None) -> tuple[str, float, float, int]:
  if len(goals) == 1: return next(iter(goals)), 1.0, 0.0, 0
  rm, sw, kid = int(state.get("drawn_room", 0) or 0), bool(state.get("have_sword")), state.get("kid", {})
  kr = kid.get("row")
  start_row = kr if isinstance(kr, int) and 0 <= kr < 3 else None
  row_paths, _ = fog._bfs_row_paths(rm, not sw, start_row=start_row)
  ordered_rows = sorted(row_paths.items(), key=lambda x: (len(x[1]), x[0][0], x[0][1]))
  g_set = set() if sw else set(fog.guard_rooms)
  front_parts: list[str] = []
  seen_front: set[tuple[int, str, int]] = set()
  for (r, row_i), p in ordered_rows:
    info = fog.rooms[r]
    unvis = [
        (d, int(info["room_links"].get(d, 0) or 0))
        for d in _DIRS
        if row_i in fog.open_exit_rows(r, d)
        and int(info["room_links"].get(d, 0) or 0) > 0
        and info["room_links"][d] not in fog.rooms
        and info["room_links"][d] not in g_set
        and (r, d, int(info["room_links"][d])) not in seen_front
    ]
    if unvis:
      seen_front.update((r, d, dst) for d, dst in unvis)
      prefix = "here" if not p else f"go {p[0][0]}({'->'.join(f'{d}:{n}' for d, n in p)})"
      front_parts.append(prefix + f"->rm{r}[{','.join(f'{d}->{dst}' for d, dst in unvis)}]")
  front = "; ".join(front_parts)
  tgts: list[str] = []
  seen_tgts: set[tuple[str, int]] = set()
  for (r, row_i), p in ordered_rows:
    info = fog.rooms[r]
    gr = (info.get("guard_rc") or (None,))[0]
    for lbl, cnd in (
        ("Sword", not sw and any(sr == row_i for sr, _ in info.get("swords", ()))),
        ("ExitOpen", sw and any(o and dr == row_i for dr, _, o in info.get("exit_doors", ()))),
        ("Guard", info.get("guard_alive") and (gr is None or gr == row_i)),
        ("Button", any(br == row_i for br, _ in info.get("buttons", ()))),
    ):
      if cnd and (lbl, r) not in seen_tgts:
        seen_tgts.add((lbl, r))
        tgts.append(f"{lbl}@rm{r}:{'here' if not p else p[0][0]}")
  prompt = f"target_exit_dir: {fog.recommended_exit_dir(state, entered_from) or 'none'} entered_from: {entered_from or 'none'}\nfrontier: {front or 'none'}\ntargets: {'; '.join(tgts) or 'none'}" + (f"\nSTALL_WARNING: {rm_t}/8 turns in rm{rm} — exit room or change row!" if rm_t >= 8 else "") + f"\nvisited={sorted(fog.rooms)} sword={int(sw)}\n{fog.render_context_map(rm, recent_rooms)}\nroom={rm} c={kid.get('col')} r={kid.get('row')} hp={state.get('hitp_curr')}\ngrid:\n" + "\n".join(f"r{i}:{r}" for i, r in enumerate(state.get("grid_overlay", []))) + f"\nhistory: {'; '.join(hist[-6:]) or 'none'}"
  for a in range(3):
    try: calls = a + 1; t0 = time.monotonic(); resp = client.decisions.create(model=model, input=prompt, questions={"goal": {"type": "choice", "instructions": _INST, "criteria": dict(goals)}}); break
    except Exception as e: (time.sleep(0.5) if a < 2 else (_ for _ in ()).throw(e))
  lat, ans = (time.monotonic() - t0) * 1000.0, (getattr(resp, "answers", None) or resp["answers"])["goal"]
  ch, conf, probs = str(ans["choice"] if isinstance(ans, Mapping) else ans.choice), float(ans["confidence"] if isinstance(ans, Mapping) else ans.confidence), (ans.get("probabilities", {}) if isinstance(ans, Mapping) else getattr(ans, "probabilities", {})) or {}
  if probs_out is not None and isinstance(probs, Mapping):
    probs_out.update({str(k): float(v) for k, v in probs.items()})
  return (ch, conf, lat, calls) if ch in goals else (*max(((str(k), float(v)) for k, v in probs.items() if str(k) in goals), key=lambda x: x[1], default=(next(iter(goals)), 1.0)), lat, calls)
def _exec_step(bridge: Any, skill: str, kw: Mapping[str, Any], state: Mapping[str, Any], fog: SimpleFogMap | None = None, fast: bool = False) -> tuple[str, bool]:
  kid, g, rm = state.get("kid", {}), state.get("guard", {}), int(state.get("drawn_room", 0) or 0)
  if kid.get("sword") == 2 and skill != "fight_guard" and not (_guard_live(g) and int(g.get("room", 0) or 0) == rm and g.get("row") == kid.get("row")): bridge.send_macro("sheathe")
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
  if skill == "safe_hang_drop" and int(state.get("is_feather_fall", 0) or 0) <= 0:
    grid, blw, row, col, kx, d = state.get("grid", []), str(state.get("below_top_row", "")), int(kid.get("row", 0)), int(kid.get("col", 0)), int(kid.get("x", 0) or 0), kw.get("dir", "R"); dc, key = (-1, "LEFT") if d == "L" else (1, "RIGHT"); pc = col + dc
    at_edge, down_vis = (col >= 8 and kx < 100) or (col <= 1 and kx >= 140), (fog is not None and int(state.get("room_links", {}).get("down", 0) or 0) in fog.rooms)
    vis_1s = row in (0, 1) and 0 <= col < 10 and 0 <= pc < 10 and row + 1 < len(grid) and str(grid[row])[pc] == "_" and str(grid[row + 1])[pc] not in ("_", "s", "L", "W", "G") and not (0 <= pc + dc < 10 and str(grid[row])[pc + dc] == "_" and str(grid[row + 1])[pc + dc] in ("_", "s")) and (kid.get("dir") == d or not (0 <= col - dc < 10 and str(grid[row])[col - dc] == "_"))
    if (at_edge and row in (0, 1)) or vis_1s: bridge.send_events([{"key": key, "down": True}, {"sleep": 0.95 if at_edge else (0.65 if kid.get("dir") == d else 0.85)}, {"key": key, "down": False}]); time.sleep(0.85); return "ok:step_drop", False
  is_headless = getattr(bridge, "_is_headless_bridge", False) is True
  if not is_headless and skill == "walk_to" and kid.get("col") in (-1, 10) and kw.get("col") == kid.get("col"): d_want = "L" if kw["col"] == -1 else "R"; k = "LEFT" if kw["col"] == -1 else "RIGHT"; bridge.send_events([{"key": k, "down": True}, {"sleep": 0.35 if kid.get("dir") == d_want else 0.65}, {"key": k, "down": False}]); time.sleep(0.3); return "reached:room_edge_step", False
  sk_kw = dict(kw)
  if fast and (skill in ("walk_to", "running_jump") or (skill == "standing_jump" and is_headless)):
    sk_kw["fast"] = True
  res = bridge.send_skill(skill, **sk_kw); return (f"{res.get('status')}:{res.get('reason')}" if isinstance(res, Mapping) else str(res)), bool(isinstance(res, Mapping) and res.get("room_changed"))
def _exec(bridge: Any, skill: str, kw: Mapping[str, Any], state: Mapping[str, Any], fog: SimpleFogMap | None = None) -> str: return _exec_step(bridge, skill, kw, state, fog)[0]
_gsig = lambda st: (tuple((g.get("row"), g.get("col"), bool(g.get("is_open"))) for g in st.get("gates", [])), str(st.get("left_edge_col", "")), str(st.get("right_edge_col", "")))
def _settle_falling_entry(bridge: Any, st: Mapping[str, Any]) -> Mapping[str, Any]:
  """Catches a ledge (`LEFTSHIFT` + `UP`) or lands cleanly when an episode starts mid-fall."""
  ks = st.get("kid", {})
  if not ks.get("alive", True):
    return st
  row_i = ks.get("row")
  act_i = ks.get("action")
  fy_i = int(ks.get("fall_y", 0) or 0)
  mid_fall = (not isinstance(row_i, int) or row_i < 0) or act_i in (3, 4) or fy_i != 0
  if not mid_fall or not hasattr(bridge, "send_events"):
    return st
  up_held = False
  try:
    bridge.send_events([{"key": "LEFTSHIFT", "down": True}])
    for _ in range(48):
      bridge.send_events([{"sleep": 1.0 / 12.0}])
      st = bridge.get_state()
      k = st.get("kid", {})
      if not k.get("alive", True):
        break
      act = k.get("action")
      kr = k.get("row")
      fy = int(k.get("fall_y", 0) or 0)
      if act in (2, 6) and not up_held:
        bridge.send_events([{"key": "UP", "down": True}])
        up_held = True
      elif up_held and act not in (2, 6):
        bridge.send_events([{"key": "UP", "down": False}, {"key": "LEFTSHIFT", "down": False}])
        up_held = False
        if act == 0 and isinstance(kr, int) and kr in (0, 1, 2) and fy == 0:
          break
      elif act == 0 and isinstance(kr, int) and kr in (0, 1, 2) and fy == 0:
        break
  finally:
    rel = [{"key": "LEFTSHIFT", "down": False}]
    if up_held:
      rel.insert(0, {"key": "UP", "down": False})
    bridge.send_events(rel)
  return st


def _settle_fall(bridge: Any, st: Mapping[str, Any]) -> Mapping[str, Any]:
  max_iters = 24 if int(st.get("is_feather_fall", 0) or 0) > 0 else 12
  for _ in range(max_iters):
    ks = st.get("kid", {})
    kr = ks.get("row")
    act = ks.get("action")
    fy = int(ks.get("fall_y", 0) or 0)
    falling = (
        not isinstance(kr, int)
        or kr not in (0, 1, 2)
        or act in (3, 4)
        or fy != 0
        or (act == 5 and ks.get("frame") in (102, 103, 104, 105, 106))
    )
    if not ks.get("alive", True) or not falling:
      break
    time.sleep(0.15)
    st = bridge.get_state()
  return st
def _dst_has_unpressed_btn_on_row(fog: SimpleFogMap, dst_rm: int, direction: str, row_i: int) -> bool:
  info = fog.rooms.get(dst_rm)
  if not info or direction not in ("left", "right"):
    return False
  dg = info.get("grid", ())
  if not (0 <= row_i < len(dg)):
    return False
  rs = str(dg[row_i])
  sup = fog.pressed_buttons | fog.noop_buttons
  c, step = (len(rs) - 1, -1) if direction == "left" else (0, 1)
  while 0 <= c < len(rs):
    ch = rs[c]
    if ch == "B" and (dst_rm, row_i, c) not in sup:
      return True
    if ch in ("W", "G", "_", "s", "M"):
      break
    c += step
  return False
def _apply_uturn_mask(goals: dict[str, str], state: Mapping[str, Any], fog: SimpleFogMap, entered_from: int | None) -> dict[str, str]:
  if entered_from is None or entered_from == int(state.get("drawn_room", 0) or 0): return goals
  kr = state.get("kid", {}).get("row")
  uturn = {
      f"GO_{d.upper()}"
      for d in _DIRS
      if int(state.get("room_links", {}).get(d, 0) or 0) == entered_from
      and not (isinstance(kr, int) and _dst_has_unpressed_btn_on_row(fog, entered_from, d, kr))
  }
  if not (uturn & set(goals)) or ((rec := fog.recommended_exit_dir(state, entered_from)) and f"GO_{rec}" in uturn): return goals
  exits, has_act = [g for g in goals if g.startswith("GO_")], any(g in goals for g in ("PRESS_BUTTON", "PICKUP_SWORD", "FIGHT_GUARD", "ENTER_EXIT_DOOR", "DRINK_POTION"))
  return goals if (len(exits) <= 1 and not has_act) else ({k: v for k, v in goals.items() if k not in uturn} or goals)
def _has_entry_hazard(st: Mapping[str, Any]) -> bool:
  """Returns whether Kid's current landing position is dead or immediately hazardous."""
  k = st.get("kid", {})
  if not k.get("alive", True):
    return True
  rm = int(st.get("drawn_room", 0) or 0)
  g = st.get("guard", {})
  kr, kc = k.get("row"), k.get("col")
  if _guard_live(g) and int(g.get("room", 0) or 0) == rm and g.get("row") == kr:
    return True
  grid = st.get("grid", ())
  if isinstance(kr, int) and 0 <= kr < len(grid) and isinstance(kc, int):
    row_s = str(grid[kr])
    for dc in (-1, 0, 1):
      nc = kc + dc
      if 0 <= nc < len(row_s) and row_s[nc] in ("_", "s", "c"):
        return True
  return False


def _dst_has_entry_pit(fog: SimpleFogMap, st: Mapping[str, Any], row: int, direction: str) -> bool:
  """Returns whether known destination room has an entry pit/spike hazard near border."""
  dst_rm = int(st.get("room_links", {}).get(direction, 0) or 0)
  if dst_rm <= 0:
    return False
  tr_info = fog.transitions.get((int(st.get("drawn_room", 0) or 0), row, direction), {})
  if tr_info.get("entry_hazard"):
    return True
  info = fog.rooms.get(dst_rm)
  if not info:
    return False
  d_grid = info.get("grid", ())
  if not (0 <= row < len(d_grid)):
    return False
  r_str = str(d_grid[row])
  span = r_str[:6] if direction == "right" else r_str[-6:]
  return any(ch in ("_", "s") for ch in span)


def _cur_has_pit_ahead(st: Mapping[str, Any], row: int, col: int, direction: str) -> bool:
  """Returns whether current room row has a multi-tile pit or spike gap ahead in ``direction``."""
  grid = st.get("grid", ())
  if not (0 <= row < len(grid)):
    return False
  r_str = str(grid[row])
  span = r_str[max(0, col + 1):] if direction == "right" else r_str[:max(0, col)]
  return "__" in span or "s" in span or "_L" in span or "L_" in span or "M" in span or "b" in span or "L" in span


def _load_student_policy(path: str | Path) -> Any:
  """Loads ``LocalStudentPolicy``, PPO ``ActorCriticPolicy``, or ``CausalTransformerPolicy`` from JSON."""
  data = json.loads(Path(path).read_text(encoding="utf-8"))
  if isinstance(data, Mapping):
    arch = str(data.get("arch", "")).strip().lower()
    if arch in ("ppo_actor_critic_gru", "causal_transformer_v1"):
      from headless.ppo_policy import policy_from_dict
      return policy_from_dict(data)
  return LocalStudentPolicy(data)


def run_episode(bridge: Any, client: Any | None = None, model: str = "gemini-decision-1", max_turns: int = 180, video_out: str | Path = "", map_out: str | Path = "", max_steps: int | None = None, memory_path: str | Path = "", use_quicksave: bool = False, trace_out: str | Path = "", student_weights: str | Path = "", student_margin: float = 0.25, student_policy: Any | None = None, student_temperature: float = 0.0, student_rng: Any = None, rl_trajectory_out: list[dict[str, Any]] | None = None, reward_fn: Callable[..., float] | None = None, adaptive_temp: bool = True, on_goal_selected: Callable[[str, str, dict[str, float], float, float], None] | None = None) -> dict[str, Any]:
  """Runs a closed-loop episode until level clear or ``max_steps``, with optional persistent map memory."""
  active_student = student_policy if student_policy is not None else (_load_student_policy(student_weights) if student_weights else None)
  if active_student is not None and hasattr(active_student, "reset_memory"):
    active_student.reset_memory()
  trace_logger = TraceLogger(trace_out) if trace_out else None
  if client is None and (active_student is None or student_margin > 0.0):
    from google import genai
    load_dotenv(dotenv_path=p if (p := Path(__file__).resolve().parents[2] / ".env").is_file() else None)
    key = os.environ.get("GEMINI_API_KEY", "")
    client = genai.Client(api_key=key, http_options={"api_version": "v1beta"}) if key else (_ for _ in ()).throw(RuntimeError("GEMINI_API_KEY is not set in environment or .env."))
  limit, ep_t0, st = (max_steps if max_steps is not None else max_turns), time.monotonic(), bridge.get_state(); start_lvl, start_rm, sw0 = int(st.get("level", 1)), int(st.get("drawn_room", 0) or 0), int(bool(st.get("have_sword", 0))); sw1, fog, vis, hist, lats, s0_lats, deaths, guards, motor_steps, s0_calls, api_calls, clr, p_rm, p_sw, p_g, l_lnch, l_hp, l_walk, pp_rm, entered_from, tr, rec_rm, pp_t, rm_t, blk, blk_g = sw0, (SimpleFogMap.load(memory_path) if memory_path else SimpleFogMap()), set(), [], [], [], 0, 0, 0, 0, 0, False, None, None, None, None, 3, None, None, None, [], [], 0, 0, {}, set()
  edge_visits: dict[tuple[int, int, str], int] = {}
  last_pressed_btn: tuple[int, int, int] | None = None
  known_open_gates: set[tuple[int, int, int]] = set()
  ever_pressed_buttons: set[tuple[int, int, int]] = set()
  wiped_for_gates: set[tuple[int, int, int]] = set()
  bounce_rm: int | None = None
  noop_btn_pos: tuple[int, int, int] | None = None
  recent_decisions: deque[tuple[int, int, int, str]] = deque(maxlen=12)
  no_progress_tr: list[int] = []
  reward_params = inspect.signature(reward_fn).parameters if reward_fn is not None else {}
  reward_has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in reward_params.values())
  if start_rm > 0 and any(g.get("type") == "exit_door" and g.get("row") == st.get("kid", {}).get("row") and abs(int(g.get("col", -9)) - int(st.get("kid", {}).get("col", 9))) <= 1 and int(g.get("tile_id", 0)) in (16, 17) and int(g.get("bg", 0)) >= 40 for g in st.get("gates", ())):
    fog.ignored_exit_rooms.add(start_rm)
  _can_qs = lambda s: bool((k := s.get("kid", {})).get("alive", True)) and int(k.get("action", 0) or 0) == 0 and int(k.get("fall_y", 0) or 0) == 0 and k.get("sword") != 2 and isinstance(k.get("row"), int) and isinstance(k.get("col"), int) and 0 <= k["row"] < len(g := s.get("grid", ())) and 0 <= k["col"] < len(str(g[k["row"]])) and str(g[k["row"]])[k["col"]] not in ("_", "s", "L")
  qs_saved, qs_key, qs_rm, qs_deaths, sprint_steps = False, None, None, 0, 0
  qs_pressed: set[tuple[int, int, int]] = set()
  qs_noop: set[tuple[int, int, int]] = set()
  def _qs(tag: Any, rm_now: int | None = None) -> None:
    nonlocal qs_saved, qs_key, qs_rm, qs_deaths, qs_pressed, qs_noop; bridge.send_events([{"key": "F6", "down": True}, {"sleep": 0.10}, {"key": "F6", "down": False}]); time.sleep(0.35); qs_saved, qs_key, qs_deaths = True, tag, 0; qs_rm = rm_now if rm_now is not None else qs_rm; qs_pressed = set(fog.pressed_buttons); qs_noop = set(fog.noop_buttons)
  def _recover_from_death_or_trap(died_rm: int, died_st: Mapping[str, Any]) -> None:
    nonlocal st, deaths, l_lnch, l_walk, pp_rm, p_rm, entered_from, pp_t, qs_saved, qs_key, qs_rm, qs_deaths, sprint_steps, last_pressed_btn, bounce_rm, noop_btn_pos
    deaths += 1
    sprint_steps = 0
    last_pressed_btn = None
    bounce_rm = None
    noop_btn_pos = None
    known_open_gates.clear()
    ever_pressed_buttons.clear()
    wiped_for_gates.clear()
    fog.observe(died_st, died=True)
    blk.clear()
    blk_g.clear()
    edge_visits.clear()
    recent_decisions.clear()
    g = died_st.get("guard", {})
    dk = died_st.get("kid", {})
    dg = died_st.get("grid", ())
    dr, dc = dk.get("row"), dk.get("col")
    dk_tile = str(dg[dr])[dc] if (isinstance(dr, int) and isinstance(dc, int) and 0 <= dr < len(dg) and 0 <= dc < len(str(dg[dr]))) else ""
    hp_fall_only = l_hp <= 1 and dk.get("room") != l_lnch[0] and dr in (0, 1) and dk_tile not in ("_", "s") if l_lnch else False
    if (
        l_lnch
        and l_lnch[1] == 2
        and l_lnch[2].startswith("safe_hang_drop")
        and not hp_fall_only
        and not (_guard_live(g) and int(g.get("room", 0) or 0) == died_rm and g.get("row") == dk.get("row"))
    ):
      fog.fatal_pits.add(l_lnch)
    if memory_path:
      fog.save(memory_path)
    l_lnch = l_walk = pp_rm = p_rm = entered_from = None
    pp_t = 0
    tr.clear()
    no_progress_tr.clear()
    rec_rm.clear()
    time.sleep(1.2)
    if use_quicksave and qs_saved and qs_deaths < 10:
      qs_deaths += 1
      bridge.send_events([{"key": "F9", "down": True}, {"sleep": 0.10}, {"key": "F9", "down": False}])
      time.sleep(0.90)
      st = bridge.get_state()
      fog.blocked_exits.clear()
      fog.pressed_buttons = set(qs_pressed)
      fog.noop_buttons = set(qs_noop)
      qs_rm = int(st.get("drawn_room", 0) or 0)
      if st.get("kid", {}).get("alive", True) and (int(st.get("level", start_lvl)) > start_lvl or available_goals(st, fog)):
        hist.append(f"rm{died_rm}:died_quickload")
        return
    bridge.send_macro("restart_level")
    st = bridge.get_state()
    if not st.get("kid", {}).get("alive", True):
      for _ in range(16):
        time.sleep(0.05)
        st = bridge.get_state()
        if st.get("kid", {}).get("alive", True):
          break
    st = _settle_falling_entry(bridge, st)
    fog.reset_dynamic_state()
    start_rm = int(st.get("drawn_room", 0) or 0)
    if active_student is not None and hasattr(active_student, "reset_memory"):
      active_student.reset_memory()
    qs_saved, qs_key, qs_rm, qs_deaths = False, None, None, 0
    hist.append(f"rm{died_rm}:died")
  st = _settle_falling_entry(bridge, st)
  with (tempfile.TemporaryDirectory() if video_out else nullcontext()) as td, (BackgroundFrameRecorder(getattr(bridge, "base_url", "http://192.168.86.57:8765"), td) if video_out else nullcontext()) as rec:
    while motor_steps < limit and not clr:
      st = _settle_fall(bridge, st); sw1, rm, kid, clr = int(bool(st.get("have_sword", sw1))), int(st.get("drawn_room", 0) or 0), st.get("kid", {}), int(st.get("level", start_lvl)) > start_lvl
      if clr: break
      if not kid.get("alive", True):
        _recover_from_death_or_trap(rm, st)
        continue
      pos_now = (rm, int(kid.get("row", 0)), int(kid.get("col", 0)))
      if noop_btn_pos != pos_now:
        noop_btn_pos = None
      orig_goals = available_goals(st, fog)
      if noop_btn_pos == pos_now:
        orig_goals.pop("PRESS_BUTTON", None)
      if not orig_goals and noop_btn_pos != pos_now:
        fog.blocked_exits.difference_update({x for x in fog.blocked_exits if x[0] == rm})
        blk.clear()
        blk_g.clear()
        orig_goals = available_goals(st, fog)
      if not orig_goals:
        time.sleep(0.6)
        st = bridge.get_state()
        if int(st.get("level", start_lvl)) > start_lvl:
          sw1, clr = int(bool(st.get("have_sword", sw1))), True
          break
        rm_now = int(st.get("drawn_room", 0) or 0)
        rem_g = available_goals(st, fog)
        if noop_btn_pos == (rm_now, int(st.get("kid", {}).get("row", 0)), int(st.get("kid", {}).get("col", 0))):
          rem_g.pop("PRESS_BUTTON", None)
        if not st.get("kid", {}).get("alive", True) or not rem_g:
          _recover_from_death_or_trap(rm_now, st)
        continue
      if sprint_steps > 0 and any(g in orig_goals for g in ("FIGHT_GUARD", "PICKUP_SWORD", "DRINK_POTION", "ENTER_EXIT_DOOR")):
        sprint_steps = 0
      if sprint_steps > 0 and any(g in orig_goals for g in ("GO_UP", "GO_DOWN")) and not any(g in orig_goals for g in ("GO_LEFT", "GO_RIGHT")):
        sprint_steps = 0
      gr_now, gc_now, kr_now = st.get("grid", []), int(kid.get("col", -1)), int(kid.get("row", -1))
      if 0 <= kr_now < len(gr_now) and 0 <= gc_now < len(str(gr_now[kr_now])) and str(gr_now[kr_now])[gc_now] == "L" and not _walkable_fn(st, None)(kr_now, gc_now) and (safe_adj := next((gc_now + dc for dc in (-1, 1) if _walkable_fn(st, None)(kr_now, gc_now + dc)), None)) is not None:
        if on_goal_selected is not None:
          nudge_goal = "GO_LEFT" if safe_adj < gc_now else "GO_RIGHT"
          on_goal_selected(nudge_goal, "walk_to", {nudge_goal: 1.0}, 1.0, 0.0)
        bridge.send_skill("walk_to", col=safe_adj)
        st = bridge.get_state()
        continue
      if use_quicksave and sprint_steps == 0 and rm > 0 and rm != start_rm and rm != qs_rm:
        qs_dl = time.monotonic() + 1.0
        polled_qs = False
        while not _can_qs(st) and int(st.get("kid", {}).get("action", 0) or 0) != 0 and time.monotonic() < qs_dl:
          time.sleep(0.05)
          st = bridge.get_state()
          kid = st.get("kid", {})
          polled_qs = True
        if polled_qs:
          orig_goals = available_goals(st, fog) or orig_goals
        if _can_qs(st):
          _qs(("room", rm), rm)
      is_new, sw_chg = (rm > 0 and rm not in vis), (p_sw is not None and sw1 != p_sw); entered_from = None if sw_chg or (bounce_rm is not None and p_rm == bounce_rm) else (p_rm if p_rm is not None and rm != p_rm else entered_from); bounce_rm = None; (vis.add(rm) if rm > 0 else None); (rec_rm.append(rm) if rm > 0 and (not rec_rm or rec_rm[-1] != rm) else None)
      if sw_chg or is_new: tr, no_progress_tr, pp_t, pp_rm = ([rm] if rm > 0 else []), ([rm] if rm > 0 else []), 0, None; edge_visits.clear()
      elif rm > 0 and (not tr or rm != tr[-1]):
        tr.append(rm)
        if not no_progress_tr or rm != no_progress_tr[-1]:
          no_progress_tr.append(rm)
        if len(tr) >= 4 and tr[-4] == tr[-2] and tr[-3] == tr[-1] and tr[-4] != tr[-3]:
          pp_t, pp_rm = 4, rm
          cycle_dirs = {d for d in _DIRS if int(st.get("room_links", {}).get(d, 0) or 0) == tr[-2]}
          cycle_goals = {f"GO_{d.upper()}" for d in cycle_dirs}
          if cycle_dirs and any(g not in cycle_goals for g in orig_goals):
            kid_row = int(kid.get("row", 0))
            for d in cycle_dirs:
              fog.blocked_exits.add((rm, kid_row, d))
            orig_goals = available_goals(st, fog) or orig_goals
          elif cycle_dirs and all(g in cycle_goals for g in orig_goals) and any(x[0] == rm for x in fog.blocked_exits):
            fog.blocked_exits.difference_update({x for x in fog.blocked_exits if x[0] == rm})
            for k_ev in [k for k in edge_visits if k[0] == rm]:
              edge_visits.pop(k_ev, None)
            orig_goals = available_goals(st, fog) or orig_goals
        elif pp_rm is not None and rm != pp_rm:
          pp_t, pp_rm = 0, None
      fog.observe(st); gsig = _gsig(st); (fog.blocked_exits.difference_update({x for x in fog.blocked_exits if x[0] == rm}), blk.clear(), blk_g.clear(), no_progress_tr.__imul__(0), no_progress_tr.append(rm) if rm > 0 else None) if p_g is not None and gsig != p_g and rm == p_rm else None
      for g_item in st.get("gates", ()):
        if isinstance(g_item, Mapping) and g_item.get("type") != "exit_door" and g_item.get("is_open") and rm > 0:
          g_key = (rm, int(g_item.get("row", -1)), int(g_item.get("col", -1)))
          wiped_for_gates.discard(g_key)
          if g_key not in known_open_gates:
            known_open_gates.add(g_key)
            if last_pressed_btn is not None:
              fog.record_button_gate_link(last_pressed_btn, g_key)
      for ek in ("left_edge_col", "right_edge_col"):
        for ri, ch in enumerate(str(st.get(ek, ""))):
          if ch == "O" and rm > 0:
            g_key = (rm, ri, -1 if ek == "left_edge_col" else 9)
            wiped_for_gates.discard(g_key)
            if g_key not in known_open_gates:
              known_open_gates.add(g_key)
              if last_pressed_btn is not None:
                fog.record_button_gate_link(last_pressed_btn, g_key)
      closed_g = {
          (rm, int(g.get("row", -1)), int(g.get("col", -1)))
          for g in st.get("gates", ())
          if isinstance(g, Mapping) and g.get("type") != "exit_door" and not g.get("is_open")
      } | {
          (rm, ri, -1 if ek == "left_edge_col" else 9)
          for ek in ("left_edge_col", "right_edge_col")
          for ri, ch in enumerate(str(st.get(ek, "")))
          if ch == "G"
      }
      if rm != p_rm and not is_new and fog.pressed_buttons and not _tiles(st, "B") and (closed_g - wiped_for_gates):
        wiped_for_gates.update(closed_g)
        to_wipe = {
            b for b in fog.pressed_buttons
            if b[0] != rm and not (b in fog.button_gate_links and not any(gk[0] == rm for gk in fog.button_gate_links[b]))
        }
        fog.pressed_buttons.difference_update(to_wipe)
        ever_pressed_buttons.difference_update(to_wipe)
      rm_t, p_rm, p_sw, p_g, pos = (rm_t + 1 if rm == p_rm else 1), rm, sw1, gsig, (rm, int(kid.get("row", 0)), int(kid.get("col", 0)))
      kid_row = pos[1]
      for (erm, erow, ed), cnt in list(edge_visits.items()):
        if erm == rm and cnt >= 2 and (rm, erow, ed) not in fog.blocked_exits:
          fog.blocked_exits.add((rm, erow, ed))
          if (nxt_orig := available_goals(st, fog)):
            orig_goals = nxt_orig
          else:
            fog.blocked_exits.discard((rm, erow, ed))
      goals = {g: d for g, d in orig_goals.items() if (rm, g) not in blk_g and (lambda sk, kw: (sk, tuple(sorted(kw.items()))) not in blk.get(pos, ()))(*next_step(st, g, fog))} if (pos in blk or any(x[0] == rm for x in blk_g)) else orig_goals
      if not goals:
        if any(x[0] == rm for x in fog.blocked_exits):
          fog.blocked_exits.difference_update({x for x in fog.blocked_exits if x[0] == rm})
          orig_goals = available_goals(st, fog) or orig_goals
          goals = {g: d for g, d in orig_goals.items() if (rm, g) not in blk_g and (lambda sk, kw: (sk, tuple(sorted(kw.items()))) not in blk.get(pos, ()))(*next_step(st, g, fog))}
        if not goals:
          blk.pop(pos, None)
          blk_g.difference_update({x for x in blk_g if x[0] == rm})
          goals = orig_goals
      rep_exits = {g for g in goals if (g.startswith("GO_") and (ed := g[3:].lower()) in _DIRS and edge_visits.get((rm, kid_row, ed), 0) >= 2) or fog.failed_goals.get((rm, kid_row, g), 0) >= 2}
      if rep_exits and len(goals) > len(rep_exits):
        goals = {k: v for k, v in goals.items() if k not in rep_exits}
      goals = _apply_uturn_mask(goals, st, fog, entered_from)
      max_ev = max((cnt for (erm, _, _), cnt in edge_visits.items() if erm == rm), default=0)
      if pp_t == 0 and rec_rm.count(rm) == 2 and max_ev < 2 and not any(g in goals for g in ("PRESS_BUTTON", "PICKUP_SWORD", "FIGHT_GUARD", "ENTER_EXIT_DOOR", "DRINK_POTION")) and (rec_dir := fog.recommended_exit_dir(st, entered_from)) and f"GO_{rec_dir}" in goals and not (len(tr) >= 2 and int(st.get("room_links", {}).get(rec_dir.lower(), 0) or 0) == tr[-2]):
        goals = {f"GO_{rec_dir}": goals[f"GO_{rec_dir}"]}
      if pp_t > 0 and len(tr) >= 2 and rm == tr[-1]:
        pp_u = {f"GO_{d.upper()}" for d in _DIRS if int(st.get("room_links", {}).get(d, 0) or 0) == tr[-2]}
        goals = {k: v for k, v in goals.items() if k not in pp_u} or {k: v for k, v in orig_goals.items() if k not in pp_u} or goals
      if len(goals) >= 2 and len(no_progress_tr) >= 3 and no_progress_tr[-3] == no_progress_tr[-1] and no_progress_tr[-2] != no_progress_tr[-1]:
        pp2_out = {f"GO_{d.upper()}" for d in _DIRS if int(st.get("room_links", {}).get(d, 0) or 0) == no_progress_tr[-2]}
        if pp2_out & set(goals):
          goals = {k: v for k, v in goals.items() if k not in pp2_out} or goals
      if sprint_steps > 0 and any(g in goals for g in ("FIGHT_GUARD", "PICKUP_SWORD", "DRINK_POTION", "ENTER_EXIT_DOOR")):
        sprint_steps = 0
      if len(goals) >= 2:
        loop_blocked = {
            g for g in goals
            if recent_decisions.count((rm, pos[1], pos[2], g)) >= 2
        }
        if loop_blocked:
          if len(goals) > len(loop_blocked):
            goals = {k: v for k, v in goals.items() if k not in loop_blocked}
          else:
            drop_g = max(
                loop_blocked,
                key=lambda g: (
                    recent_decisions.count((rm, pos[1], pos[2], g)),
                    max(
                        i for i, d in enumerate(recent_decisions)
                        if d == (rm, pos[1], pos[2], g)
                    ),
                ),
            )
            goals = {k: v for k, v in goals.items() if k != drop_g}
      used_s0, blocked_goals_rm = False, tuple(sorted({g for (brm, g) in blk_g if brm == rm} | {g for g in goals if fog.failed_goals.get((rm, kid_row, g), 0) >= 2}))
      goal_probs: dict[str, float] = {}
      rec_dir = fog.recommended_exit_dir(st, entered_from) if (sprint_steps > 0 and len(goals) > 1) else ""
      rec_dst = int(st.get("room_links", {}).get(rec_dir.lower(), 0) or 0) if rec_dir in ("LEFT", "RIGHT") else 0
      rec_is_closed_gate = rec_dst in fog.rooms and (
          any("G" in str(fog.rooms[rec_dst].get(ek, "")) for ek in ("left_edge_col", "right_edge_col"))
          or any(not o for _, _, o in fog.rooms[rec_dst].get("non_exit_gates", ()))
          or any("G" in str(rw) for rw in fog.rooms[rec_dst].get("grid", ()))
      )
      down_dst = int(st.get("room_links", {}).get("down", 0) or 0)
      unvis_down_cur = "GO_DOWN" in goals and down_dst > 0 and down_dst not in fog.rooms and kid_row in fog.open_exit_rows(rm, "down") and not rec_is_closed_gate
      if sprint_steps > 0 and len(goals) > 1 and not unvis_down_cur and rec_dir in ("LEFT", "RIGHT") and f"GO_{rec_dir}" in goals and not (len(tr) >= 2 and rec_dst == tr[-2]):
        goal, conf, lat, calls = f"GO_{rec_dir}", 1.0, 0.0, 0
        goal_probs = {goal: 1.0}
      else:
        if active_student is not None and len(goals) > 1:
          eff_temp = max(float(student_temperature), 0.85) if (adaptive_temp and (rm_t >= 3 or pp_t > 0 or max_ev >= 2)) else float(student_temperature)
          s0_dec = active_student.decide(st, fog, goals, entered_from=entered_from, room_turns=rm_t, blocked_goals=blocked_goals_rm, recent_rooms=rec_rm, temperature=eff_temp, rng=student_rng)
          if student_margin <= 0.0 or (s0_dec.margin >= student_margin and pp_t == 0 and rm_t < 6):
            goal, conf, lat, calls = s0_dec.goal, s0_dec.confidence, s0_dec.latency_ms, 0
            raw_probs = getattr(s0_dec, "probs", None)
            goal_probs = {str(k): float(v) for k, v in raw_probs.items()} if isinstance(raw_probs, Mapping) and raw_probs else {goal: float(conf)}
            s0_calls += 1; s0_lats.append(s0_dec.latency_ms); used_s0 = True
        if not used_s0:
          s1_probs_buf: dict[str, float] = {}
          goal, conf, lat, calls = _decide(client, model, st, goals, fog, hist, rm_t, entered_from, rec_rm, probs_out=s1_probs_buf)
          if len(goals) == 1:
            goal_probs = {goal: 1.0}
          elif s1_probs_buf:
            goal_probs = {g: float(s1_probs_buf[g]) for g in goals if g in s1_probs_buf} or {goal: float(conf)}
          else:
            goal_probs = {goal: float(conf)}
          if trace_logger is not None and len(goals) > 1:
            legal_p = {g: max(0.0, float(s1_probs_buf.get(g, 0.0))) for g in goals}
            p_sum = sum(legal_p.values())
            norm_p = {g: v / p_sum for g, v in legal_p.items()} if p_sum > 0.0 else {g: (1.0 if g == goal else 0.0) for g in goals}
            trace_logger.buffer_step(level=int(st.get("level", start_lvl) or start_lvl), room=rm, grid_tensor=extract_grid_tensor(st), candidate_features=extract_candidate_features(st, fog, goals, entered_from=entered_from, room_turns=rm_t, blocked_goals=blocked_goals_rm, recent_rooms=rec_rm), teacher_choice=goal, teacher_probs=norm_p, source="S1", s2_override=False)
      recent_decisions.append((rm, pos[1], pos[2], goal))
      rl_cand_feats = extract_candidate_features(st, fog, goals, entered_from=entered_from, room_turns=rm_t, blocked_goals=blocked_goals_rm, recent_rooms=rec_rm) if (rl_trajectory_out is not None and used_s0 and len(goals) > 1) else {}
      pre_vis_n, pre_btns_n, pre_sw_v, pre_guards_v = len(vis), len(fog.pressed_buttons), sw1, guards
      turn_new_room, turn_drank, turn_injured_healed, turn_opened_gate, turn_failed, turn_cycle = False, False, False, False, False, bool(pp_t > 0)
      (rec.set_hud(goal.replace("_", " ")) if rec is not None else None); api_calls += calls; (lats.append(lat) if calls else None); commit_rm, commit_sw, noop_streak = rm, sw1, 0
      for step_i in range(min(12, limit - motor_steps)):
        if step_i > 0:
          st = _settle_fall(bridge, st); clr = int(st.get("level", start_lvl)) > start_lvl
          if clr or not st.get("kid", {}).get("alive", True) or int(st.get("drawn_room", 0) or 0) != commit_rm or int(bool(st.get("have_sword", sw1))) != commit_sw: break
          fog.observe(st); gsig = _gsig(st); (fog.blocked_exits.difference_update({x for x in fog.blocked_exits if x[0] == commit_rm}), blk.clear(), blk_g.clear()) if p_g is not None and gsig != p_g else None; p_g = gsig
          cg = available_goals(st, fog)
          if (goal != "FLEE_GUARD" and "FLEE_GUARD" in cg) or (goal != "DRINK_POTION" and "DRINK_POTION" in cg) or goal not in cg:
            break
        ck = st.get("kid", {}); pos, pre_x = (commit_rm, int(ck.get("row", 0)), int(ck.get("col", 0))), int(ck.get("x", 0))
        try:
          skill, kw = next_step(st, goal, fog)
        except ValueError:
          break
        on_chomper = 0 <= pos[1] < len(st.get("grid", ())) and 0 <= pos[2] < len(str(st["grid"][pos[1]])) and str(st["grid"][pos[1]])[pos[2]] == "c"
        if sprint_steps > 0 and goal in ("GO_LEFT", "GO_RIGHT") and not on_chomper and (skill == "running_jump" or (skill == "walk_to" and kw.get("col") in (-1, 10) and pos[2] not in (-1, 10))) and not _dst_has_entry_pit(fog, st, pos[1], goal[3:].lower()) and not _cur_has_pit_ahead(st, pos[1], pos[2], goal[3:].lower()):
          skill, kw = "blind_sprint", {"dir": goal[3], "max_sec": 20.0}
        if step_i > 0 and (skill, tuple(sorted(kw.items()))) in blk.get(pos, ()): blk_g.add((commit_rm, goal)); break
        if on_goal_selected is not None and step_i == 0:
          on_goal_selected(goal, skill, dict(goal_probs), float(conf), float(lat))
        l_lnch, l_hp, wc = (commit_rm, pos[1], f"{skill}_{kw['dir']}" if "dir" in kw else skill), int(st.get("hitp_curr", 3) or 3), (kw.get("col") if skill == "walk_to" and kw.get("col") not in (-1, 10) else None)
        if use_quicksave and skill == "fight_guard" and qs_key != ("fight", commit_rm, pos[1]) and _can_qs(st): _qs(("fight", commit_rm, pos[1]))
        if wc is not None and pos[2] not in (-1, 10) and int(wc) not in (0, 9) and l_walk == (commit_rm, pos[1], int(wc)) and abs(int(wc) - pos[2]) == 1: wd, mac, tmac = (("L", "step_left", "turn_left") if int(wc) < pos[2] else ("R", "step_right", "turn_right")); (bridge.send_macro(tmac), time.sleep(0.35)) if ck.get("dir") != wd else None; res = bridge.send_macro(mac); time.sleep(0.35); status, rm_chg, l_walk = (f"macro:{res.get('status', 'ok')}" if isinstance(res, Mapping) else "macro:step"), bool(isinstance(res, Mapping) and res.get("room_changed")), None
        else:
          open_row_gate = any(isinstance(g_it, Mapping) and g_it.get("is_open") and g_it.get("type") != "exit_door" and int(g_it.get("row", -1)) == pos[1] for g_it in st.get("gates", ()))
          row_s_fast = str(st.get("grid", ())[pos[1]]) if 0 <= pos[1] < len(st.get("grid", ())) else ""
          fast_sj_plate = skill == "standing_jump" and "b" in row_s_fast and not any(hz in row_s_fast for hz in ("__", "_s", "s_", "_L", "L_", "ss"))
          status, rm_chg = _exec_step(bridge, skill, kw, st, fog, fast=(sprint_steps > 0 or (open_row_gate and ((skill == "walk_to" and kw.get("col") in (-1, 10)) or fast_sj_plate)) or (skill == "walk_to" and kw.get("col") in (-1, 10) and goal != "FIGHT_GUARD" and _guard_live(st.get("guard", {})) and st.get("guard", {}).get("room") == commit_rm and st.get("guard", {}).get("row") == pos[1]))); l_walk = (commit_rm, pos[1], int(wc)) if wc is not None else None
        if skill == "blind_sprint" and any(r in status for r in ("passed_gate", "dropped_row", "wall_or_closed_gate")):
          sprint_steps = 0
        motor_steps += 1; sprint_steps = max(0, sprint_steps - 1); guards += int(status == "ok:guard_defeated"); logging.info("Step %d (api=%d) rm=%d c=%d r=%d -> %s/%s (%.3f, %.1fms) => %s", motor_steps, api_calls, commit_rm, pos[2], pos[1], goal, skill, conf, lat, status)
        ed = "left" if (kw.get("col") == -1 or pos[2] == 0) else "right"; es = str(st.get(f"{ed}_edge_col", "")); ((fog.blocked_exits.add((commit_rm, 0, "up") if goal == "GO_UP" else (commit_rm, pos[1], ed)), fog.pressed_buttons.difference_update({b for b in fog.pressed_buttons if b[0] == commit_rm}), fog.noop_buttons.difference_update({b for b in fog.noop_buttons if b[0] == commit_rm})) if ((status == "stopped:wall_blocked" and skill == "walk_to" and kw.get("col") in (-1, 10) and (not es or (pos[1] < len(es) and es[pos[1]] in ("G", "W")))) or (status == "failed:no_climbable_ledge" and skill == "climb_ledge" and ((goal == "GO_UP" and pos[1] == 0) or (pos[2] in (0, 9) and ((pos[2] == 0 and kw.get("dir") == "L") or (pos[2] == 9 and kw.get("dir") == "R")))))) else None)
        post, grid = bridge.get_state(), st.get("grid", []); (time.sleep(1.2), post := bridge.get_state()) if skill == "walk_to" and isinstance(kw.get("col"), int) and int(post.get("drawn_room", commit_rm) or commit_rm) == commit_rm and int(post.get("kid", {}).get("row", 0)) == pos[1] and pos[1] < len(grid) and 0 <= kw["col"] < 10 and str(grid[pos[1]])[kw["col"]] == "L" else None
        (time.sleep(0.18), post := bridge.get_state()) if sprint_steps == 0 and int(post.get("level", start_lvl)) <= start_lvl and (rm_chg or int(post.get("drawn_room", commit_rm) or commit_rm) != commit_rm) else None
        (time.sleep(1.6), post := bridge.get_state()) if goal == "PICKUP_SWORD" and not int(post.get("have_sword", sw1)) and _tiles(st, "S") and not _tiles(post, "S") else None
        if int(post.get("level", start_lvl)) > start_lvl: sw1, clr, st = int(bool(post.get("have_sword", sw1))), True, post; break
        if skill == "enter_exit_door":
          fog.ignored_exit_rooms.add(commit_rm)
          if commit_rm in fog.rooms:
            fog.rooms[commit_rm]["exit_doors"] = []
        sw1, pk = int(bool(post.get("have_sword", sw1))), post.get("kid", {}); ppos = (int(post.get("drawn_room", commit_rm) or commit_rm), int(pk.get("row", 0)), int(pk.get("col", 0))); entered_new = ppos[0] > 0 and ppos[0] not in vis; (vis.add(ppos[0]) if ppos[0] > 0 else None); turn_new_room = turn_new_room or entered_new; on_btn = ppos[0] == commit_rm and 0 <= ppos[1] < len(grid) and 0 <= ppos[2] < len(str(grid[ppos[1]])) and str(grid[ppos[1]])[ppos[2]] == "B"
        hist.append(f"rm{commit_rm} c{pos[2]}r{pos[1]}:{f'approach_{goal}' if skill == 'walk_to' and ((goal == 'PRESS_BUTTON' and not on_btn) or goal in ('PICKUP_SWORD', 'ENTER_EXIT_DOOR')) else goal}:{skill}->{status}"); low = status.lower(); failed = low.startswith(("failed:", "timeout", "skipped:")) or any(t in low for t in ("climbed=false", "max_retries", "wall_blocked", "wall_hit", "did_not_drop", "timeout", "unsafe_drop_aborted")); noop = failed or (skill == "fight_guard" and status == "stopped:pit_in_front") or (skill not in ("walk_to", "fight_guard", "pickup", "enter_exit_door", "drink_potion") and ppos == pos) or (skill not in ("fight_guard", "pickup", "drink_potion") and abs(int(pk.get("x", 0)) - pre_x) <= 4 and ppos == pos); turn_failed = turn_failed or any(t in low for t in ("failed:", "timeout", "max_retries", "wall_hit"))
        if any(t in low for t in ("no_climbable_ledge", "max_retries", "timeout", "died")):
          fog.record_failed_goal(commit_rm, pos[1], goal)
        if status == "stopped:unsafe_drop_aborted" and l_lnch and l_lnch[1] == 2:
          fog.fatal_pits.add(l_lnch)
        pre_o = {(g.get("row"), g.get("col")) for g in st.get("gates", []) if g.get("is_open")}
        opened_any = any(g.get("is_open") and (g.get("row"), g.get("col")) not in pre_o for g in post.get("gates", [])) or any(b == "G" and a != "G" for ek in ("left_edge_col", "right_edge_col") for b, a in zip(str(st.get(ek, "")), str(post.get(ek, ""))))
        if ppos[0] != commit_rm and not goal.startswith("GO_") and status == "stopped:room_changed":
          bounce_rm = commit_rm
        if ppos[0] > 0:
          for g_item in post.get("gates", ()):
            if isinstance(g_item, Mapping) and g_item.get("type") != "exit_door" and g_item.get("is_open"):
              g_key = (ppos[0], int(g_item.get("row", -1)), int(g_item.get("col", -1)))
              wiped_for_gates.discard(g_key)
              if g_key not in known_open_gates:
                known_open_gates.add(g_key)
                if last_pressed_btn is not None:
                  fog.record_button_gate_link(last_pressed_btn, g_key)
          for ek in ("left_edge_col", "right_edge_col"):
            for ri, ch in enumerate(str(post.get(ek, ""))):
              if ch == "O":
                g_key = (ppos[0], ri, -1 if ek == "left_edge_col" else 9)
                wiped_for_gates.discard(g_key)
                if g_key not in known_open_gates:
                  known_open_gates.add(g_key)
                  if last_pressed_btn is not None:
                    fog.record_button_gate_link(last_pressed_btn, g_key)
        guard_defeated = status == "ok:guard_defeated" or (_guard_live(st.get("guard", {})) and not _guard_live(post.get("guard", {})))
        st_hp_i, st_hpm_i, post_hp_i = int(st.get("hitp_curr", 0) or 0), int(st.get("hitp_max", 0) or 0), int(post.get("hitp_curr", 0) or 0)
        if st_hp_i < st_hpm_i and post_hp_i > st_hp_i:
          turn_injured_healed = True
        drank_potion = (skill == "drink_potion" and not failed) or post_hp_i > st_hp_i or int(post.get("hitp_max", 0) or 0) > st_hpm_i or int(post.get("is_feather_fall", 0) or 0) > int(st.get("is_feather_fall", 0) or 0)
        turn_drank = turn_drank or drank_potion
        btn_now = (commit_rm, ppos[1], ppos[2])
        new_gate_opened = opened_any and btn_now not in ever_pressed_buttons
        turn_opened_gate = turn_opened_gate or new_gate_opened
        if ppos[0] != commit_rm and ppos[0] > 0:
          links = st.get("room_links", {})
          exit_dir = goal[3:].lower() if (goal.startswith("GO_") and goal[3:].lower() in _DIRS and int(links.get(goal[3:].lower(), 0) or 0) in (0, ppos[0])) else next((d for d in _DIRS if int(links.get(d, 0) or 0) == ppos[0]), "")
          if exit_dir:
            fog.record_transition(commit_rm, pos[1], exit_dir, dst_rm=ppos[0], dst_row=ppos[1], ok=bool(pk.get("alive", True)), died=not bool(pk.get("alive", True)), entry_hazard=_has_entry_hazard(post))
            if pk.get("alive", True) and not (entered_new or sw1 != commit_sw or guard_defeated or drank_potion or new_gate_opened):
              edge_visits[(commit_rm, pos[1], exit_dir)] = edge_visits.get((commit_rm, pos[1], exit_dir), 0) + 1
        elif failed and goal.startswith("GO_") and goal[3:].lower() in _DIRS:
          fog.record_transition(commit_rm, pos[1], goal[3:].lower(), ok=False, died=not bool(pk.get("alive", True)), entry_hazard=not bool(pk.get("alive", True)))
        if entered_new or sw1 != commit_sw or guard_defeated or drank_potion or new_gate_opened:
          edge_visits.clear()
          no_progress_tr = [ppos[0]] if ppos[0] > 0 else []
        if goal == "PRESS_BUTTON" and on_btn and (not failed or ppos != pos):
          pg = post.get("gates", []); ex_g = [g for g in pg if g.get("type") == "exit_door"]; in_cl = any(not g.get("is_open") for g in pg if g.get("type") != "exit_door") or (bool(ex_g) and not any(g.get("is_open") for g in ex_g)); op = opened_any
          first_press = btn_now not in ever_pressed_buttons
          ever_pressed_buttons.add(btn_now)
          last_pressed_btn = btn_now
          fog.record_button_pressed(commit_rm, ppos[1], ppos[2], opened_gate=op or (status != "reached:already_at_col" and not in_cl)) if (op or status != "reached:already_at_col" or not in_cl) else None; (fog.blocked_exits.clear() if (op or (first_press and status != "reached:already_at_col")) else None); (blk.setdefault(pos, set()).add((skill, tuple(sorted(kw.items())))) if status == "reached:already_at_col" else blk.clear())
          if status == "reached:already_at_col" and not op and ppos == pos:
            noop_btn_pos = btn_now
          if not op and not in_cl and fog.exit_rooms:
            fog.button_pressed_after_exit = True
          if op or first_press:
            no_progress_tr = [ppos[0]] if ppos[0] > 0 else []
          if (op or first_press) and not op and not in_cl and any(r != commit_rm and (any("G" in str(info.get(ek, "")) for ek in ("left_edge_col", "right_edge_col")) or any(not o for _, _, o in info.get("non_exit_gates", ())) or any("G" in str(rw) for rw in info.get("grid", ()))) for r, info in fog.rooms.items()):
            sprint_steps = 14
          st = post; break
        (blk.clear(), blk_g.clear()) if ppos[0] != commit_rm and not failed else (blk.setdefault(pos, set()).add((skill, tuple(sorted(kw.items())))) if (noop and status != "failed:fell") else None); noop_streak, st = (noop_streak + 1 if noop else 0), post
        if use_quicksave and sprint_steps == 0 and ppos[0] == commit_rm and commit_rm != start_rm and commit_rm != qs_rm and _can_qs(post):
          _qs(("room", commit_rm), commit_rm)
        if ppos[0] == commit_rm and ppos[1] != pos[1] and entered_from is not None and entered_from in fog.rooms:
          eg = fog.rooms[entered_from].get("grid", ())
          lo_r, hi_r = min(pos[1], ppos[1]), max(pos[1], ppos[1])
          if len(eg) >= 3 and all("_" not in str(eg[ri]) and "L" not in str(eg[ri]) for ri in range(lo_r, hi_r)):
            entered_from = None
            tr = [commit_rm]
            no_progress_tr = [commit_rm]
        if not pk.get("alive", True) or ppos[0] != commit_rm or (sprint_steps > 0 and goal == "GO_DOWN" and ppos[1] > pos[1]) or sw1 != commit_sw or status == "ok:guard_defeated" or status == "stopped:unsafe_drop_aborted" or (skill == "climb_ledge" and failed) or (goal == "FIGHT_GUARD" and not _guard_live(post.get("guard", {}))) or noop_streak >= 2: break
      if rl_trajectory_out is not None:
        end_rm_now = int(st.get("drawn_room", commit_rm) or commit_rm)
        turn_died = not bool(st.get("kid", {}).get("alive", True))
        if end_rm_now > 0 and end_rm_now != commit_rm and ((len(tr) >= 2 and end_rm_now == tr[-2]) or (len(tr) >= 3 and end_rm_now == tr[-3])):
          turn_cycle = True
        turn_zero_chg = not (turn_new_room or (len(vis) > pre_vis_n) or (len(fog.pressed_buttons) > pre_btns_n) or (sw1 > pre_sw_v) or turn_drank or (guards > pre_guards_v) or turn_opened_gate)
        turn_immediate_revisit = bool(end_rm_now > 0 and end_rm_now != commit_rm and len(tr) >= 2 and end_rm_now == tr[-2] and turn_zero_chg)
        if reward_fn is not None:
          r_kw: dict[str, Any] = dict(new_room=turn_new_room or (len(vis) > pre_vis_n), button_pressed=len(fog.pressed_buttons) > pre_btns_n, sword_picked_up=(sw1 > pre_sw_v), potion_drunk=turn_drank, guard_defeated=(guards > pre_guards_v), cleared=clr, cycle_revisit=turn_cycle, failed_or_stalled=turn_failed, died=turn_died)
          if reward_has_var_kw or "injured_healed" in reward_params:
            r_kw["injured_healed"] = turn_injured_healed
          if reward_has_var_kw or "immediate_revisit" in reward_params:
            r_kw["immediate_revisit"] = turn_immediate_revisit
          step_r = float(reward_fn(**r_kw))
        else:
          step_r = 0.0
        rl_trajectory_out.append({"room": commit_rm, "goal": goal, "candidate_features": rl_cand_feats, "reward": step_r, "done": bool(clr or turn_died), "cleared": bool(clr), "died": bool(turn_died)})
      if pp_t > 0: pp_t -= 1; tr, pp_rm = (([rm] if rm > 0 else []), None) if pp_t == 0 else (tr, pp_rm)
    finalize_video(rec, td, video_out, cleared=clr) if video_out and rec is not None else None
  (trace_logger.flush_episode(cleared=clr) if trace_logger is not None else None); (fog.save(memory_path) if memory_path else None); (fog.save(map_out) if map_out else None); return {"model": model, "start_level": start_lvl, "have_sword_start": sw0, "have_sword_end": sw1, "turns": motor_steps, "motor_steps": motor_steps, "s0_calls": s0_calls, "api_calls": api_calls, "wall_sec": round(time.monotonic() - ep_t0, 2), "visited_rooms": sorted(vis or fog.rooms), "guards_defeated": guards, "deaths": deaths, "cleared": clr, "s0_p50_ms": round(_pct(s0_lats, 50.0), 3), "s0_p95_ms": round(_pct(s0_lats, 95.0), 3), "p50_latency_ms": round(_pct(lats, 50.0), 1), "p95_latency_ms": round(_pct(lats, 95.0), 1)}
def main(argv: Sequence[str]) -> None:
  """Abseil CLI entrypoint for running ``simple_agent``."""
  if len(argv) > 1: raise app.UsageError(f"Unexpected arguments: {argv[1:]}")
  f = flags.FLAGS; print(json.dumps(run_episode(PiBridgeClient(base_url=f.bridge_url, timeout_s=35.0), model=f.model, max_turns=(f.max_steps if f.max_steps > 0 else f.max_turns), video_out=f.video_out, map_out=f.map_out, memory_path=f.memory_path, use_quicksave=f.use_quicksave, trace_out=f.trace_out, student_weights=f.student_weights, student_margin=f.student_margin, adaptive_temp=f.adaptive_temp)))
if __name__ == "__main__":
  [flags.DEFINE_string(n, df, hp) for n, df, hp in (("bridge_url", "http://192.168.86.57:8765", "Pi bridge URL."), ("model", "gemini-decision-1", "Decisions model."), ("video_out", "", "WebM path."), ("map_out", "", "Map JSON path."), ("memory_path", "", "Persistent fog-of-war memory JSON path."), ("trace_out", "", "Optional JSONL path to log teacher decision traces."), ("student_weights", "", "Optional compact JSON weights path for System 0 local student."))]; flags.DEFINE_float("student_margin", 0.25, "Minimum System 0 margin (<=0.0 for 100% pure local)."); flags.DEFINE_integer("max_turns", 180, "Max turns.", lower_bound=1); flags.DEFINE_integer("max_steps", 0, "Max motor steps (overrides max_turns if > 0).", lower_bound=0); flags.DEFINE_boolean("use_quicksave", False, "Quicksave (F6) on room entry / pre-fight and quickload (F9) on death."); flags.DEFINE_boolean("adaptive_temp", True, "Bump student sampling temperature when repeating a room/cycle."); app.run(main)
