"""Deterministic intra-room Dijkstra navigator and room-goal planner."""

from collections.abc import Callable, Mapping
import heapq
from typing import Any

from pop_agent.world_map import _WALKABLE_LEDGE_TILES, find_tiles, has_visible_closed_gate

_GOAL_EXITS = (("GO_LEFT", "left"), ("GO_RIGHT", "right"), ("GO_UP", "up"), ("GO_DOWN", "down"))


def _same_room_guard_rc(state: Mapping[str, Any]) -> tuple[int, int] | None:
  """Returns ``(row, col)`` of an alive guard in the current room, else ``None``."""
  guard, room = state.get("guard", {}), int(state.get("drawn_room", 0) or 0)
  if guard.get("alive") and int(guard.get("room", 0) or 0) == room:
    r, c = guard.get("row"), guard.get("col")
    if isinstance(r, int) and isinstance(c, int):
      if (c < 0 or c >= 10) and isinstance(guard.get("x"), int) and int(guard["x"]) > 0:
        c = min(9, max(0, (int(guard["x"]) - 58) // 14))
      return (r, c)
  return None


def _build_walkable_fn(state: Mapping[str, Any], guard_rc: tuple[int, int] | None) -> Callable[[int, int], bool]:
  """Builds tile walkability predicate enforcing pits, walls, gates, loose floors, and guards."""
  grid, below, gates = [str(r) for r in state.get("grid", [])], str(state.get("below_top_row", "")), state.get("gates", [])
  closed_non_exit = {(int(g["row"]), int(g["col"])) for g in gates if g.get("type") != "exit_door" and not g.get("is_open")}
  open_gates = {(int(g["row"]), int(g["col"])) for g in gates if g.get("is_open")}

  def _is_walkable(r: int, c: int) -> bool:
    if not (0 <= r < len(grid) and 0 <= c < len(grid[r])):
      return False
    ch = grid[r][c]
    if ch in ("_", "s", "W") or (r, c) in closed_non_exit or (ch == "G" and (r, c) not in open_gates):
      return False
    if ch == "L" and ((r < len(grid) - 1 and c < len(grid[r + 1]) and grid[r + 1][c] in ("_", "s")) or (r == 2 and c < len(below) and below[c] in ("_", "s"))):
      return False
    return guard_rc is None or (r, c) != guard_rc

  return _is_walkable


def _run_dijkstra(state: Mapping[str, Any], world_map: Any = None) -> tuple[dict[Any, int], dict[Any, tuple[Any, str, Any]], tuple[int, int] | None, tuple[int, int]]:
  """Computes lowest-cost intra-room paths from Kid's current ``(row, col)``."""
  kid, grid = state.get("kid", {}), [str(r) for r in state.get("grid", [])]
  k_row, k_col, kx = kid.get("row"), kid.get("col"), int(kid.get("x", 0) or 0)
  if isinstance(k_row, int) and isinstance(k_col, int) and 0 <= k_row < len(grid) and 0 < kx < 210:
    if (k_col <= 1 and kx >= 140) or (k_col >= 8 and kx < 100) or (0 <= k_col < len(grid[k_row]) and grid[k_row][k_col] in ("W", "G")):
      k_col = min(10 if k_col >= 8 and kx >= 198 else 9, max(-1 if kx < 58 else 0, (kx - 58) // 14))
  if not isinstance(k_row, int) or not isinstance(k_col, int) or not (0 <= k_row < len(grid) and -1 <= k_col <= 10): return {}, {}, None, (-1, -1)
  start, guard_rc = (k_row, k_col), _same_room_guard_rc(state)
  is_walkable = _build_walkable_fn(state, guard_rc)
  room, links = int(state.get("drawn_room", 0) or 0), state.get("room_links", {})
  left_edge, right_edge = str(state.get("left_edge_col", "")), str(state.get("right_edge_col", ""))
  above, below = str(state.get("above_bottom_row", "")), str(state.get("below_top_row", ""))
  unarmed_guards = {int(r) for r in getattr(world_map, "guard_rooms", ())} if not state.get("have_sword") else set()
  blocked_exits = set(getattr(world_map, "_blocked_exits", ()))
  down_info = world_map.get_room(int(links.get("down", 0) or 0)) if hasattr(world_map, "get_room") else None
  down_r1 = str(down_info["grid"][1]) if down_info and len(down_info.get("grid", [])) > 1 else ""; fatal_at = world_map.fatal_actions_for if hasattr(world_map, "fatal_actions_for") else (lambda _rm, _r: set())
  sj2_cost = 4 if any(g.get("is_open") and g.get("type") != "exit_door" for g in state.get("gates", [])) else 7

  def _can_cross(r_idx: int, direction: str) -> bool:
    dst = int(links.get(direction, 0) or 0)
    return dst > 0 and dst not in unarmed_guards and (room, r_idx, direction) not in blocked_exits

  def _border_ok(edge_str: str, row: int, req: bool = False) -> bool:
    if len(edge_str) <= row or edge_str[row] not in ("_", "s", "W", "G"): return len(edge_str) > row or not req
    return not req and edge_str[row] == "_" and len(edge_str) > row + 1 and edge_str[row + 1] in (_WALKABLE_LEDGE_TILES - {"L"})

  dist: dict[Any, int] = {start: 0}
  prev: dict[Any, tuple[Any, str, Any]] = {}
  seq, heap = 0, [(0, 0, start)]

  def _relax(u: Any, d_u: int, v: Any, cost: int, kind: str, payload: Any) -> None:
    nonlocal seq
    nd = d_u + cost
    if nd < dist.get(v, 10**9):
      dist[v], prev[v] = nd, (u, kind, payload)
      seq += 1
      heapq.heappush(heap, (nd, seq, v))

  def _relax_jump(u: tuple[int, int], d_u: int, land_c: int, cross_col: int, edge_dir: str, edge_str: str, cost: int, skill: str, dir_ch: str) -> None:
    pl = (skill, {"dir": dir_ch})
    if 0 <= land_c < 10 and is_walkable(u[0], land_c):
      _relax(u, d_u, (u[0], land_c), cost, "skill", pl)
    elif land_c == cross_col and _can_cross(u[0], edge_dir) and _border_ok(edge_str, u[0], req=True):
      _relax(u, d_u, f"GO_{edge_dir.upper()}", cost, "skill", pl)

  while heap:
    d_u, _, u = heapq.heappop(heap)
    if d_u != dist.get(u) or not isinstance(u, tuple): continue
    r, c = u
    if c in (-1, 10):
      edge_dir, edge_str, in_c = ("left", left_edge, 0) if c == -1 else ("right", right_edge, 9)
      if _can_cross(r, edge_dir) and (_border_ok(edge_str, r) or grid[r][in_c] == "O"): _relax(u, d_u, f"GO_{edge_dir.upper()}", 1, "walk_exit", {"col": c})
      if is_walkable(r, in_c): _relax(u, d_u, (r, in_c), 1, "walk", None)
      elif r in (0, 1) and grid[r][in_c] == "_" and is_walkable(r + 1, in_c) and (len(edge_str) <= r or edge_str[r] != "G" or (c == -1 and kx >= 58)): _relax(u, d_u, (r + 1, in_c), 4, "skill", ("safe_hang_drop", {"dir": "R" if c == -1 else "L"}))
      continue
    for dc, dir_ch, edge_dir, edge_str, cross_col, edge_c in ((-1, "L", "left", left_edge, -1, 0), (1, "R", "right", right_edge, 10, 9)):
      if 0 <= c + dc < 10 and is_walkable(r, c + dc): _relax(u, d_u, (r, c + dc), 1, "walk", None)
      if c == edge_c and _can_cross(r, edge_dir) and (_border_ok(edge_str, r) or grid[r][edge_c] == "O") and grid[r][edge_c] not in ("_", "s", "W", "G"): _relax(u, d_u, f"GO_{edge_dir.upper()}", 1, "walk_exit", {"col": cross_col})
      if 0 <= c + dc < 10 and grid[r][c + dc] in ("_", "s", "L"): _relax_jump(u, d_u, c + 2 * dc, cross_col, edge_dir, edge_str, 4, "standing_jump", dir_ch)
      if 0 <= c + 2 * dc < 10 and grid[r][c + dc] in ("_", "L") and grid[r][c + 2 * dc] in ("_", "L"): _relax_jump(u, d_u, c + 3 * dc, cross_col, edge_dir, edge_str, sj2_cost, "standing_jump", dir_ch)
      if (is_walkable(r, c) or u == start) and 0 <= c - dc < 10 and is_walkable(r, c - dc):
        rj_cost = 8 if (0 <= c - 3 * dc < 10 and grid[r][c - 3 * dc] in ("W", "G", "O")) else 5
        for w in (2, 3):
          if all(0 <= c + k * dc < 10 and grid[r][c + k * dc] in ("_", "s", "L") for k in range(1, w + 1)): _relax_jump(u, d_u, c + (w + 1) * dc, cross_col, edge_dir, edge_str, rj_cost, "running_jump", dir_ch)
      if (is_walkable(r, c) or u == start) and 0 <= c + dc < 10 and is_walkable(r, c + dc) and 0 <= c - 2 * dc < 10 and grid[r][c - 2 * dc] in ("W", "G", "O"):
        if all(0 <= c + (k + 1) * dc < 10 and grid[r][c + (k + 1) * dc] in ("_", "s", "L") for k in range(1, 4)): _relax_jump(u, d_u, c + 5 * dc, cross_col, edge_dir, edge_str, 5, "running_jump", dir_ch)
      if r > 0 and grid[r - 1][c] == "_":
        c_pl = ("climb_ledge", {"dir": dir_ch})
        if 0 <= c + dc < 10 and is_walkable(r - 1, c + dc): _relax(u, d_u, (r - 1, c + dc), 4, "skill", c_pl)
        elif c == edge_c and len(edge_str) > r - 1 and edge_str[r - 1] in _WALKABLE_LEDGE_TILES and _can_cross(r, edge_dir): _relax(u, d_u, f"GO_{edge_dir.upper()}", 4, "skill", c_pl)
      if r == 0 and _can_cross(0, "up") and len(above) > c:
        if above[c] == "_" and 0 <= c + dc < len(above) and above[c + dc] in _WALKABLE_LEDGE_TILES:
          _relax(u, d_u, "GO_UP", 4, "skill", ("climb_ledge", {"dir": dir_ch}))
        elif above[c] in _WALKABLE_LEDGE_TILES and 0 <= c - dc < len(above) and above[c - dc] == "_" and not is_walkable(0, c - dc):
          _relax(u, d_u, "GO_UP", 4, "skill", ("climb_ledge", {"dir": dir_ch}))
      pit_c = c + dc
      if 0 <= pit_c < 10 and grid[r][pit_c] == "_" and f"safe_hang_drop_{dir_ch}" not in fatal_at(room, r):
        h_pl = ("safe_hang_drop", {"dir": dir_ch})
        if r in (0, 1) and is_walkable(r + 1, pit_c):
          _relax(u, d_u, (r + 1, pit_c), 4, "skill", h_pl)
        elif r == 2 and _can_cross(2, "down") and len(below) > pit_c:
          if below[pit_c] in (_WALKABLE_LEDGE_TILES - {"L"}): _relax(u, d_u, "GO_DOWN", 4, "skill", h_pl)
          elif below[pit_c] == "_" and not (len(down_r1) > pit_c and down_r1[pit_c] in ("_", "s")): _relax(u, d_u, "GO_DOWN", 10, "skill", h_pl)
    if r == 2 and _can_cross(2, "down"):
      for lc in (c, c - 1, c + 1):
        if 0 <= lc < 10 and grid[2][lc] == "L" and (len(below) <= lc or below[lc] != "s"):
          _relax(u, d_u, "GO_DOWN", 4, "loose_drop", {"col": lc})

  return dist, prev, guard_rc, start


def _reconstruct_path(prev: Mapping[Any, tuple[Any, str, Any]], start: tuple[int, int], target: Any) -> list[tuple[str, Any, Any]]:
  """Reconstructs ``[(kind, next_node, payload), ...]`` from ``start`` to ``target``."""
  steps: list[tuple[str, Any, Any]] = []
  cur = target
  while cur != start:
    parent, kind, payload = prev[cur]
    steps.append((kind, cur, payload))
    cur = parent
  steps.reverse()
  return steps


def _flee_plan(
    state: Mapping[str, Any], dist: Mapping[Any, int], prev: Mapping[Any, tuple[Any, str, Any]],
    guard_rc: tuple[int, int] | None, start: tuple[int, int],
) -> tuple[bool, str, dict[str, Any]] | None:
  """Returns ``(in_flee_dir, skill, kwargs)`` when unarmed on guard's ``(room, row)``."""
  if state.get("have_sword") or guard_rc is None or guard_rc[0] != start[0]:
    return None
  kid, guard = state.get("kid", {}), state.get("guard", {})
  gx, kx = int(guard.get("x", 0) or 0), int(kid.get("x", 0) or 0)
  flee_step = -1 if (gx > kx or (gx == kx and guard_rc[1] >= start[1])) else 1
  flee_dir, exit_goal = ("L", "GO_LEFT") if flee_step == -1 else ("R", "GO_RIGHT")
  if exit_goal in dist and all(s[0] in ("walk", "walk_exit") for s in _reconstruct_path(prev, start, exit_goal)):
    return True, "walk_to", {"col": -1 if flee_step == -1 else 10}
  is_walkable = _build_walkable_fn(state, guard_rc)
  furthest = start[1]
  while 0 <= furthest + flee_step < 10 and is_walkable(start[0], furthest + flee_step):
    furthest += flee_step
  if furthest != start[1]:
    return True, "walk_to", {"col": furthest}
  for _, (parent, kind, payload) in prev.items():
    if parent == start and kind == "skill" and payload[1].get("dir") == flee_dir:
      return True, payload[0], dict(payload[1])
  for _, (parent, kind, payload) in prev.items():
    if parent == start and kind == "skill":
      return False, payload[0], dict(payload[1])
  return None


def _select_targets(state: Mapping[str, Any], world_map: Any, dist: Mapping[Any, int], guard_rc: tuple[int, int] | None) -> dict[str, tuple[Any, str]]:
  """Returns reachable ``{goal_name: (target_node, description)}`` entries."""
  room, links = int(state.get("drawn_room", 0) or 0), state.get("room_links", {})
  targets: dict[str, tuple[Any, str]] = {
      g: (g, f"Exit {d} into room {int(links.get(d, 0) or 0)}") for g, d in _GOAL_EXITS if g in dist
  }
  noop_set, ngates = set(getattr(world_map, "noop_buttons", ())), [g for g in state.get("gates", []) if g.get("type") != "exit_door"]
  suppressed = noop_set if (any(not g.get("is_open") for g in ngates) if ngates else has_visible_closed_gate(state)) else (noop_set | set(getattr(world_map, "pressed_buttons", ())))
  for ch in ("B", "b"):
    btns = [(r, c) for r, c in find_tiles(state, ch) if (r, c) in dist and (room, r, c) not in suppressed]
    if btns:
      best = min(btns, key=lambda rc: dist[rc])
      targets["PRESS_BUTTON"] = (best, f"Press switch button at (r={best[0]}, c={best[1]})")
      break
  if not state.get("have_sword"):
    swords = [rc for rc in find_tiles(state, "S") if rc in dist]
    if swords:
      best = min(swords, key=lambda rc: dist[rc])
      targets["PICKUP_SWORD"] = (best, f"Standing ON sword at (r={best[0]}, c={best[1]}): pick up sword NOW!" if dist[best] == 0 else f"Pick up sword at (r={best[0]}, c={best[1]})")
  if state.get("have_sword") and guard_rc is not None:
    g_cands = [(guard_rc[0], gc) for gc in (guard_rc[1], guard_rc[1] - 1, guard_rc[1] + 1) if 0 <= gc < 10 and (guard_rc[0], gc) in dist]
    if g_cands:
      targets["FIGHT_GUARD"] = (min(g_cands, key=lambda rc: dist[rc]), f"Fight guard at (r={guard_rc[0]}, c={guard_rc[1]})")
  all_doors = [g for g in state.get("gates", []) if g.get("type") == "exit_door"]
  open_doors = [g for g in all_doors if g.get("is_open")]
  door_tiles = (
      sorted([(int(g["row"]), int(g["col"])) for g in open_doors if (int(g["row"]), int(g["col"])) in dist],
             key=lambda rc: (dist[rc], 0 if any(d.get("row") == rc[0] and d.get("col") == rc[1] and d.get("tile_id") == 16 for d in open_doors) else 1))
      if all_doors else sorted([rc for rc in find_tiles(state, "E") if rc in dist], key=lambda rc: dist[rc])
  )
  if door_tiles:
    targets["ENTER_EXIT_DOOR"] = (door_tiles[0], f"Enter open exit door at (r={door_tiles[0][0]}, c={door_tiles[0][1]})")
  return targets


def available_room_goals(state: Mapping[str, Any], world_map: Any = None) -> dict[str, str]:
  """Returns reachable room-level goals mapped to concise choice descriptions."""
  dist, prev, guard_rc, start = _run_dijkstra(state, world_map)
  if start == (-1, -1): return {}
  flee = _flee_plan(state, dist, prev, guard_rc, start)
  if flee is not None and flee[0]: return {"FLEE_GUARD": "Flee immediately away from armed guard while unarmed"}
  targets = _select_targets(state, world_map, dist, guard_rc)
  if state.get("have_sword") and guard_rc is not None and guard_rc[0] == start[0] and "FIGHT_GUARD" in targets:
    if state.get("kid", {}).get("sword") == 2 or all(s[0] == "walk" for s in _reconstruct_path(prev, start, targets["FIGHT_GUARD"][0])):
      return {"FIGHT_GUARD": targets["FIGHT_GUARD"][1]}
  goals = {k: desc for k, (_, desc) in targets.items()}
  if flee is not None: goals["FLEE_GUARD"] = "Escape away from armed guard while unarmed"
  return goals


def next_motor_step(state: Mapping[str, Any], goal: str, world_map: Any = None) -> tuple[str, dict[str, Any]]:
  """Translates ``goal`` into the next concrete ``(skill_or_action, kwargs)`` step."""
  dist, prev, guard_rc, start = _run_dijkstra(state, world_map)
  if goal == "FLEE_GUARD":
    flee = _flee_plan(state, dist, prev, guard_rc, start)
    if flee is None: raise ValueError("Goal 'FLEE_GUARD' is not available from current state.")
    return flee[1], flee[2]
  targets = _select_targets(state, world_map, dist, guard_rc)
  if goal not in targets: raise ValueError(f"Goal {goal!r} is not reachable from current state.")
  steps = _reconstruct_path(prev, start, targets[goal][0])
  if not steps:
    if goal == "PICKUP_SWORD": return "pickup", {}
    if goal == "ENTER_EXIT_DOOR": return "enter_exit_door", {"col": start[1]}
    return ("fight_guard", {"max_sec": 25.0}) if goal == "FIGHT_GUARD" else ("walk_to", {"col": start[1]})
  i = 0
  while i < len(steps) and steps[i][0] == "walk":
    i += 1
  if i > 0:
    last_col = steps[i - 1][1][1]
    if i == len(steps):
      if goal == "ENTER_EXIT_DOOR": return "enter_exit_door", {"col": last_col}
      return ("fight_guard", {"max_sec": 25.0}) if goal == "FIGHT_GUARD" else ("walk_to", {"col": last_col})
    return ("walk_to", dict(steps[i][2])) if steps[i][0] == "walk_exit" else ("walk_to", {"col": last_col})
  kind, _, payload = steps[0]
  return ("walk_to", dict(payload)) if kind in ("walk_exit", "loose_drop") else (payload[0], dict(payload[1]))
