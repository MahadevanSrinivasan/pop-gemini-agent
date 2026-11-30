"""Fair Fog-of-War world map built strictly from live SDLPoP /state telemetry."""

from collections import deque
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from absl import logging

_DIR_KEYS: tuple[str, ...] = ("left", "right", "up", "down")
_WALKABLE_LEDGE_TILES = frozenset(".TPBbLDpSt+EO")


def _row_can_reach_side(row_str: str, direction: str) -> bool:
  """Returns ``True`` if ``row_str`` has walkable floor reaching edge ``direction`` without an intervening wall."""
  if not row_str:
    return False
  seq = row_str if direction == "left" else reversed(row_str)
  for ch in seq:
    if ch == "W":
      return False
    if ch != "_":
      return True
  return False


def find_tiles(state: Mapping[str, Any], chars: str) -> list[tuple[int, int]]:
  """Returns ``(row, col)`` positions of ``chars`` within ``state['grid']``."""
  return [
      (r, c)
      for r, row_str in enumerate(state.get("grid", []))
      for c, ch in enumerate(row_str)
      if ch in chars
  ]


def find_climbable_ledges(state: Mapping[str, Any]) -> list[str]:
  """Detects climbable ledges on ``row - 1`` (or ``above_bottom_row`` when ``row == 0``)."""
  kid, grid = state.get("kid", {}), state.get("grid", [])
  row = kid.get("row")
  if not isinstance(row, int) or row < 0 or row >= len(grid):
    return []
  if row == 0:
    above = str(state.get("above_bottom_row", ""))
    if not above:
      return []
    row_tag = "above_r2"
  else:
    above = str(grid[row - 1])
    row_tag = f"r={row - 1}"
  cur_row = str(grid[row])
  ledges: list[str] = []
  for c, ch in enumerate(above):
    if ch not in _WALKABLE_LEDGE_TILES:
      continue
    if c + 1 < len(above) and above[c + 1] == "_" and (
        c + 1 < len(cur_row) and cur_row[c + 1] not in ("_", "W", "s")
    ):
      ledges.append(f"({row_tag} c={c} -> climb_ledge_L from c={c + 1})")
    if c - 1 >= 0 and above[c - 1] == "_" and (
        c - 1 < len(cur_row) and cur_row[c - 1] not in ("_", "W", "s")
    ):
      ledges.append(f"({row_tag} c={c} -> climb_ledge_R from c={c - 1})")
  if row > 0:
    left_edge = str(state.get("left_edge_col", ""))
    if (
        len(left_edge) > row - 1
        and left_edge[row - 1] in _WALKABLE_LEDGE_TILES
        and len(above) > 0
        and above[0] == "_"
        and len(cur_row) > 0
        and cur_row[0] not in ("_", "W", "s")
    ):
      ledges.append(f"(r={row - 1} c=-1(left_edge) -> climb_ledge_L from c=0)")
    right_edge = str(state.get("right_edge_col", ""))
    if (
        len(right_edge) > row - 1
        and right_edge[row - 1] in _WALKABLE_LEDGE_TILES
        and len(above) > 9
        and above[9] == "_"
        and len(cur_row) > 9
        and cur_row[9] not in ("_", "W", "s")
    ):
      ledges.append(f"(r={row - 1} c=10(right_edge) -> climb_ledge_R from c=9)")
  return ledges


def pit_has_spikes_below(state: Mapping[str, Any], col: int) -> bool:
  """Returns ``True`` if dropping into ``col`` from Kid's row hits spikes ``s``."""
  kid, grid = state.get("kid", {}), state.get("grid", [])
  row = kid.get("row")
  if not isinstance(row, int) or not (0 <= row < len(grid)) or col < 0:
    return False
  for r in range(row, len(grid)):
    row_str = str(grid[r])
    if col >= len(row_str):
      return False
    ch = row_str[col]
    if ch == "s":
      return True
    if ch != "_":
      return False
  below = str(state.get("below_top_row", ""))
  return col < len(below) and below[col] == "s"


def visible_vertical_links(state: Mapping[str, Any]) -> tuple[int, int]:
  """Returns ``(up_room, down_room)`` gated by ceiling/floor openings."""
  links = state.get("room_links", {})
  above = str(state.get("above_bottom_row", ""))
  grid = state.get("grid", [])
  up_room = int(links.get("up", 0) or 0) if "_" in above else 0
  down_room = (
      int(links.get("down", 0) or 0)
      if len(grid) > 2 and any(ch in str(grid[2]) for ch in ("_", "L"))
      else 0
  )
  return up_room, down_room


def is_row_path_clear(row_str: str, start_col: int, end_col: int) -> bool:
  """Returns ``True`` if no empty pit ``_`` or spikes ``s`` lies between columns."""
  if not (0 <= start_col < len(row_str) and 0 <= end_col < len(row_str)):
    return False
  if row_str[end_col] in ("_", "s"):
    return False
  lo, hi = min(start_col, end_col), max(start_col, end_col)
  return all(row_str[c] not in ("_", "s") for c in range(lo + 1, hi))


def _first_gap_info(
    row_str: str,
    row: int,
    col: int,
    step: int,
    edge_str: str,
    closed_gates: set[int],
) -> tuple[int, str]:
  """Returns ``(width, landing_tile)`` of the first ``_``/``s`` gap ahead of ``col`` in ``step`` direction."""
  c = col + step
  while 0 <= c < len(row_str):
    if row_str[c] in ("W", "G") or c in closed_gates:
      return 0, ""
    if row_str[c] in ("_", "s"):
      width, cc = 0, c
      while 0 <= cc < len(row_str) and row_str[cc] in ("_", "s"):
        width += 1
        cc += step
      if 0 <= cc < len(row_str):
        landing = "G" if cc in closed_gates else row_str[cc]
        return width, landing
      landing = edge_str[row] if len(edge_str) > row else ""
      if landing in ("_", "s"):
        width += 1
      return width, landing
    c += step
  return 0, ""


def has_visible_closed_gate(state: Mapping[str, Any]) -> bool:
  """Returns ``True`` if a closed gate ``'G'`` is visible in ``grid`` or room borders."""
  return (
      any("G" in str(r_str) for r_str in state.get("grid", []))
      or "G" in str(state.get("left_edge_col", ""))
      or "G" in str(state.get("right_edge_col", ""))
  )


def structural_blocked_actions(
    state: Mapping[str, Any],
    guard_rooms: Sequence[int] = (),
    pressed_buttons: Collection[tuple[int, int, int]] = (),
    noop_buttons: Collection[tuple[int, int, int]] = (),
    target_exit_dir: str = "",
) -> set[str]:
  """Masks impossible edge walks, unreachable targets across pits/spikes, and unarmed guard entries."""
  kid, grid, links = state.get("kid", {}), state.get("grid", []), state.get("room_links", {})
  col, row = kid.get("col"), kid.get("row")
  room = int(state.get("drawn_room", 0) or 0)
  pressed_set = set(pressed_buttons)
  noop_set = set(noop_buttons)
  unarmed_guard_set = (
      {int(r) for r in guard_rooms}
      if not state.get("have_sword") and guard_rooms
      else set()
  )
  blocked: set[str] = set()
  if isinstance(row, int) and isinstance(col, int) and 0 <= row < len(grid):
    row_str = str(grid[row])
    left_edge = str(state.get("left_edge_col", ""))
    right_edge = str(state.get("right_edge_col", ""))
    if col == 0 and len(row_str) > 0 and row_str[0] == "W":
      blocked.add("walk_left")
    if col == 0 and len(left_edge) > row and left_edge[row] in ("_", "s"):
      blocked.update({"walk_left", "running_jump_L", "standing_jump_L"})
    if col == 9 and len(row_str) > 9 and row_str[9] == "W":
      blocked.add("walk_right")
    if col == 9 and len(right_edge) > row and right_edge[row] in ("_", "s"):
      blocked.update({"walk_right", "running_jump_R", "standing_jump_R"})
    reachable_buttons = [
        c for r, c in find_tiles(state, "Bb")
        if r == row and is_row_path_clear(row_str, col, c)
    ]
    has_closed_gate = has_visible_closed_gate(state)
    if not reachable_buttons or all(
        (room, row, c) in noop_set
        or (not has_closed_gate and (room, row, c) in pressed_set)
        for c in reachable_buttons
    ):
      blocked.add("press_button")
    if state.get("have_sword") or not any(
        is_row_path_clear(row_str, col, c) for r, c in find_tiles(state, "S") if r == row
    ):
      blocked.add("pickup_sword")
    doors = [g for g in state.get("gates", []) if g.get("type") == "exit_door" and g.get("row") == row]
    if doors:
      primary = next((d for d in doors if d.get("tile_id") == 16), doors[0])
      exit_col = int(primary["col"]) if primary.get("is_open") else None
    else:
      exit_col = row_str.index("E") if "E" in row_str else None
    if exit_col is None or not is_row_path_clear(row_str, col, exit_col):
      blocked.add("enter_exit_door")
    left_pits = [c for c in range(min(col, len(row_str) - 1), -1, -1) if row_str[c] == "_"]
    if not left_pits or pit_has_spikes_below(state, left_pits[0]):
      blocked.add("safe_hang_drop_L")
    right_pits = [c for c in range(max(0, col), len(row_str)) if row_str[c] == "_"]
    if not right_pits or pit_has_spikes_below(state, right_pits[0]):
      blocked.add("safe_hang_drop_R")
    ledges = find_climbable_ledges(state)
    if not any("climb_ledge_L" in entry for entry in ledges):
      blocked.add("climb_ledge_L")
    if not any("climb_ledge_R" in entry for entry in ledges):
      blocked.add("climb_ledge_R")
    closed_gates = {
        int(g["col"])
        for g in state.get("gates", [])
        if g.get("row") == row and not g.get("is_open")
    }
    left_link = int(links.get("left", 0) or 0)
    if (
        col == 0
        and target_exit_dir == "LEFT"
        and left_link > 0
        and left_link not in unarmed_guard_set
        and 0 not in closed_gates
        and len(row_str) > 0
        and row_str[0] not in ("W", "G", "_", "s")
        and (not left_edge or (len(left_edge) > row and left_edge[row] not in ("W", "G", "_", "s")))
    ):
      blocked.add("climb_ledge_L")
    right_link = int(links.get("right", 0) or 0)
    if (
        col == 9
        and target_exit_dir == "RIGHT"
        and right_link > 0
        and right_link not in unarmed_guard_set
        and 9 not in closed_gates
        and len(row_str) > 9
        and row_str[9] not in ("W", "G", "_", "s")
        and (not right_edge or (len(right_edge) > row and right_edge[row] not in ("W", "G", "_", "s")))
    ):
      blocked.add("climb_ledge_R")
    for dir_ch, step, edge_key in (
        ("L", -1, "left_edge_col"),
        ("R", 1, "right_edge_col"),
    ):
      gap_w, landing = _first_gap_info(
          row_str, row, col, step, str(state.get(edge_key, "")), closed_gates
      )
      if gap_w >= 4 or (gap_w > 0 and landing in ("W", "G")):
        blocked.update({f"running_jump_{dir_ch}", f"standing_jump_{dir_ch}"})
      elif gap_w in (2, 3):
        blocked.add(f"standing_jump_{dir_ch}")
  else:
    blocked.update({
        "press_button",
        "pickup_sword",
        "enter_exit_door",
        "safe_hang_drop_L",
        "safe_hang_drop_R",
        "climb_ledge_L",
        "climb_ledge_R",
    })
  if not state.get("have_sword") and isinstance(col, int) and guard_rooms:
    guard_set = {int(r) for r in guard_rooms}
    if int(links.get("right", 0) or 0) in guard_set and col >= 5:
      blocked.update({
          "walk_right",
          "step_to_edge_R",
          "running_jump_R",
          "climb_ledge_R",
          "standing_jump_R",
          "safe_hang_drop_R",
      })
    if int(links.get("left", 0) or 0) in guard_set and col <= 4:
      blocked.update({
          "walk_left",
          "step_to_edge_L",
          "running_jump_L",
          "climb_ledge_L",
          "standing_jump_L",
          "safe_hang_drop_L",
      })
  return blocked


class FogOfWarMap:
  """Zero-spoiler room graph populated solely from rooms the Prince visits."""

  def __init__(self) -> None:
    """Initializes an empty fog-of-war room graph."""
    self._rooms: dict[int, dict[str, Any]] = {}
    self._visit_counts: dict[int, int] = {}
    self._blocked_exits: set[tuple[int, int, str]] = set()
    self._fatal_pits: set[tuple[int, int, str]] = set()
    self._pressed_buttons: set[tuple[int, int, int]] = set()
    self._noop_buttons: set[tuple[int, int, int]] = set()
    self._current_room: int | None = None
    self._turns_in_current_room: int = 0

  @property
  def visited_rooms(self) -> list[int]:
    """Returns sorted visited room IDs."""
    return sorted(self._rooms)

  @property
  def visit_counts(self) -> dict[int, int]:
    """Returns a copy of per-room observation counts."""
    return dict(self._visit_counts)

  @property
  def turns_in_current_room(self) -> int:
    """Returns consecutive turns observed in the current room."""
    return self._turns_in_current_room

  @property
  def guard_rooms(self) -> list[int]:
    """Returns sorted room IDs where an alive guard was observed."""
    return sorted(rm for rm, info in self._rooms.items() if info.get("guard_alive"))

  @property
  def fatal_pits(self) -> set[tuple[int, int, str]]:
    """Returns a copy of ``(room, row, action)`` pairs that caused a fall/hazard death."""
    return set(self._fatal_pits)

  @property
  def pressed_buttons(self) -> set[tuple[int, int, int]]:
    """Returns a copy of ``(room, row, col)`` buttons pressed in the current life."""
    return set(self._pressed_buttons)

  @property
  def noop_buttons(self) -> set[tuple[int, int, int]]:
    """Returns a copy of ``(room, row, col)`` buttons that opened no visible gate."""
    return set(self._noop_buttons)

  def get_room(self, room: int) -> dict[str, Any] | None:
    """Returns stored telemetry for ``room`` if visited, else ``None``."""
    return self._rooms.get(room)

  def to_dict(self) -> dict[str, Any]:
    """Serializes the self-discovered fog-of-war map into JSON-safe telemetry."""
    return {
        "visited_rooms": self.visited_rooms,
        "visit_counts": {str(k): v for k, v in sorted(self._visit_counts.items())},
        "guard_rooms": self.guard_rooms,
        "pressed_buttons": [list(x) for x in sorted(self._pressed_buttons)],
        "noop_buttons": [list(x) for x in sorted(self._noop_buttons)],
        "blocked_exits": [list(x) for x in sorted(self._blocked_exits)],
        "fatal_pits": [list(x) for x in sorted(self._fatal_pits)],
        "rooms": {
            str(rm): {
                **info,
                "open_exits": {
                    d: self._open_exit_rows(rm, d)
                    for d in _DIR_KEYS if int(info["room_links"].get(d, 0) or 0) > 0
                },
            }
            for rm, info in sorted(self._rooms.items())
        },
    }

  def observe(self, state: Mapping[str, Any], died: bool = False) -> None:
    """Records live ``/state`` observations for ``drawn_room`` only."""
    room = int(state.get("drawn_room", 0) or 0)
    if room <= 0:
      return
    self._visit_counts[room] = self._visit_counts.get(room, 0) + 1
    if room == self._current_room:
      self._turns_in_current_room += 1
    else:
      self._current_room = room
      self._turns_in_current_room = 1

    links_raw = state.get("room_links", {})
    gates = [dict(g) for g in state.get("gates", [])]
    exit_doors = [
        (int(g["row"]), int(g["col"]), bool(g.get("is_open")))
        for g in gates if g.get("type") == "exit_door"
    ]
    non_exit_gates = [
        (int(g["row"]), int(g["col"]), bool(g.get("is_open")))
        for g in gates if g.get("type") != "exit_door"
    ]
    entry = self._rooms.setdefault(room, {"deaths": 0, "guard_alive": False})
    entry.update({
        "grid": [str(r) for r in state.get("grid", [])],
        "room_links": {d: int(links_raw.get(d, 0) or 0) for d in _DIR_KEYS},
        "above_bottom_row": str(state.get("above_bottom_row", "")),
        "below_top_row": str(state.get("below_top_row", "")),
        "left_edge_col": str(state.get("left_edge_col", "")),
        "right_edge_col": str(state.get("right_edge_col", "")),
        "gates": gates,
        "exit_doors": exit_doors,
        "non_exit_gates": non_exit_gates,
        "swords": [] if state.get("have_sword") else find_tiles(state, "S"),
        "buttons": find_tiles(state, "Bb"),
    })
    guard = state.get("guard", {})
    if int(guard.get("room", 0) or 0) == room:
      entry["guard_alive"] = bool(guard.get("alive", False))
      entry["guard_rc"] = (guard.get("row"), guard.get("col"))
    if died:
      entry["deaths"] = int(entry.get("deaths", 0)) + 1
    logging.debug(
        "FogOfWarMap rm=%d (visits=%d, room_turns=%d)",
        room, self._visit_counts[room], self._turns_in_current_room,
    )

  def mark_exit_blocked(self, room: int, row: int, direction: str) -> None:
    """Marks ``direction`` from ``room`` on ``row`` as genuinely wall/gate-blocked."""
    norm_dir = {"L": "left", "R": "right", "U": "up", "D": "down"}.get(
        direction.upper(), direction.lower()
    )
    if room > 0 and row >= 0 and norm_dir in _DIR_KEYS:
      self._blocked_exits.add((room, row, norm_dir))

  def clear_room_exit_blocks(self, room: int) -> None:
    """Clears per-row exit blocks for ``room`` (e.g. after a gate opens)."""
    self._blocked_exits = {
        item for item in self._blocked_exits if item[0] != room
    }

  def clear_all_exit_blocks(self) -> None:
    """Clears all recorded exit blocks (e.g. when a switch button opens a gate)."""
    self._blocked_exits.clear()

  def record_button_pressed(
      self, room: int, row: int, col: int, opened_gate: bool = True
  ) -> None:
    """Records a switch button ``(room, row, col)`` as pressed in the current life."""
    if room > 0 and row >= 0 and col >= 0:
      key = (room, row, col)
      self._pressed_buttons.add(key)
      if opened_gate:
        self._noop_buttons.discard(key)
      else:
        self._noop_buttons.add(key)

  def is_button_pressed(self, room: int, row: int, col: int) -> bool:
    """Returns ``True`` if button ``(room, row, col)`` was already pressed."""
    return (room, row, col) in self._pressed_buttons

  def reset_dynamic_state(self) -> None:
    """Clears pressed buttons and exit blocks on death/restart while keeping fatal pits and guard rooms."""
    self._pressed_buttons.clear()
    self._noop_buttons.clear()
    self._blocked_exits.clear()

  def record_fatal_action(self, room: int, row: int, action: str) -> None:
    """Records a launch ``(room, row, action)`` that resulted in death."""
    if room > 0 and row >= 0 and action:
      self._fatal_pits.add((room, row, action))

  def fatal_actions_for(self, room: int, row: int) -> set[str]:
    """Returns actions previously recorded as fatal from ``(room, row)``."""
    return {act for rm, r, act in self._fatal_pits if rm == room and r == row}

  def _can_reach_side_or_boundary_ledge(
      self, room: int, grid: Sequence[str], r: int, direction: str, edge_col: str
  ) -> bool:
    """Returns ``True`` if row ``r`` reaches ``direction`` directly or via a climbable boundary ledge."""
    row_str = grid[r]
    if _row_can_reach_side(row_str, direction):
      return True
    edge_idx = 0 if direction == "left" else 9
    return (
        len(edge_col) > r
        and edge_col[r] in _WALKABLE_LEDGE_TILES
        and len(row_str) > edge_idx
        and row_str[edge_idx] == "_"
        and r + 1 < len(grid)
        and len(grid[r + 1]) > edge_idx
        and grid[r + 1][edge_idx] not in ("_", "W", "s")
        and (room, r + 1, direction) not in self._blocked_exits
    )

  def _open_exit_rows(self, room: int, direction: str) -> list[int]:
    """Returns unblocked walkable row indices in ``room`` for ``direction``."""
    info = self._rooms.get(room)
    grid = info.get("grid", []) if info else []
    if direction in ("left", "right"):
      if not grid:
        return [] if any((room, r, direction) in self._blocked_exits for r in range(3)) else [0]
      edge_col = str(info.get(f"{direction}_edge_col", "")) if info else ""
      return [
          r for r in range(len(grid))
          if not (len(edge_col) > r and edge_col[r] in ("G", "W"))
          and self._can_reach_side_or_boundary_ledge(room, grid, r, direction, edge_col)
          and (room, r, direction) not in self._blocked_exits
      ]
    if direction == "up":
      above = str(info.get("above_bottom_row", "")) if info else ""
      if "_" in above and (room, 0, "up") not in self._blocked_exits:
        return [0]
      return []
    if direction == "down":
      if (
          len(grid) > 2
          and any(ch in grid[2] for ch in ("_", "L"))
          and (room, 2, "down") not in self._blocked_exits
      ):
        return [2]
      return []
    return []

  def _is_direction_blocked(self, room: int, direction: str) -> bool:
    """Returns ``True`` iff every walkable row in ``room`` is blocked for ``direction``."""
    return not self._open_exit_rows(room, direction)

  def _format_exit_dir(self, room: int, direction: str) -> str:
    """Formats ``direction`` with open row suffix (e.g. ``left(r0)``) when partially blocked."""
    if direction in ("left", "right") and any(
        rm == room and d == direction for rm, _, d in self._blocked_exits
    ):
      open_rows = self._open_exit_rows(room, direction)
      if open_rows:
        return f"{direction}({','.join(f'r{r}' for r in open_rows)})"
    return direction

  def unexplored_neighbors(self, room: int) -> list[str]:
    """Returns directions from ``room`` leading to unvisited, unblocked rooms (> 0)."""
    info = self._rooms.get(room)
    if info is None:
      return []
    links = info.get("room_links", {})
    return [
        d for d in _DIR_KEYS
        if not self._is_direction_blocked(room, d)
        and int(links.get(d, 0) or 0) > 0
        and links[d] not in self._rooms
    ]

  def _bfs_visited(self, start_room: int, avoid_guard_rooms: bool) -> dict[int, list[tuple[str, int]]]:
    """Computes shortest paths from ``start_room`` strictly over visited, unblocked rooms."""
    if start_room not in self._rooms:
      return {}
    paths: dict[int, list[tuple[str, int]]] = {start_room: []}
    queue: deque[int] = deque([start_room])
    while queue:
      rm = queue.popleft()
      if avoid_guard_rooms and rm != start_room and self._rooms[rm].get("guard_alive"):
        continue
      for d in _DIR_KEYS:
        if self._is_direction_blocked(rm, d):
          continue
        dst = int(self._rooms[rm]["room_links"].get(d, 0) or 0)
        if dst in self._rooms and dst not in paths:
          paths[dst] = paths[rm] + [(d, dst)]
          queue.append(dst)
    return paths

  def recommended_exit_dir(self, room: int, have_sword: int | bool) -> str:
    """Returns first BFS exit direction (LEFT/RIGHT/UP/DOWN or '') toward target or frontier."""
    paths = self._bfs_visited(room, avoid_guard_rooms=not bool(have_sword))
    ordered = sorted(paths.items(), key=lambda item: (len(item[1]), item[0]))
    if not have_sword:
      for rm, path in ordered:
        if self._rooms[rm].get("swords"):
          return path[0][0].upper() if path else ""
    else:
      for rm, path in ordered:
        if any(o for _, _, o in self._rooms[rm].get("exit_doors", [])):
          return path[0][0].upper() if path else ""
      cur_info = self._rooms.get(room, {})
      if cur_info.get("exit_doors") and any(
          (room, r, c) not in self._noop_buttons for r, c in cur_info.get("buttons", ())
      ):
        return ""
    cur_info = self._rooms.get(room, {})
    cur_links = cur_info.get("room_links", {})
    guard_set = {int(r) for r in self.guard_rooms} if not have_sword else set()
    for d, edge_key, g_col in (("left", "left_edge_col", 0), ("right", "right_edge_col", 9)):
      dst = int(cur_links.get(d, 0) or 0)
      has_open = "O" in str(cur_info.get(edge_key, "")) or any(
          c == g_col and o for _, c, o in cur_info.get("non_exit_gates", ())
      )
      if (
          has_open
          and dst > 0
          and dst not in self._rooms
          and dst not in guard_set
          and not self._is_direction_blocked(room, d)
      ):
        return d.upper()
    for rm, path in ordered:
      unexp = self.unexplored_neighbors(rm)
      if unexp:
        return (path[0][0] if path else unexp[0]).upper()
    return ""

  def _format_room_features(self, info: Mapping[str, Any]) -> str:
    """Formats discovered features for a single visited room."""
    tags: list[str] = []
    if info.get("swords"):
      tags.append(f"S@{info['swords']}")
    if info.get("buttons"):
      tags.append(f"B@{info['buttons']}")
    if info.get("exit_doors"):
      tags.append("E[" + ",".join(f"({r},{c},{'open' if o else 'closed'})" for r, c, o in info["exit_doors"]) + "]")
    if info.get("non_exit_gates"):
      tags.append("G[" + ",".join(f"({r},{c},{'open' if o else 'closed'})" for r, c, o in info["non_exit_gates"]) + "]")
    if "guard_rc" in info:
      tags.append(f"Guard={'alive' if info.get('guard_alive') else 'dead'}@{info['guard_rc']}")
    if info.get("deaths"):
      tags.append(f"deaths={info['deaths']}")
    return " ".join(tags) if tags else "none"

  def _format_targets(
      self, current_room: int, have_sword: int | bool, paths: Mapping[int, list[tuple[str, int]]]
  ) -> list[str]:
    """Formats shortest visited-room paths to known Sword/Button/Exit targets."""
    notes: list[str] = []
    for rm, path in sorted(paths.items(), key=lambda item: (len(item[1]), item[0])):
      info = self._rooms[rm]
      hint = "here" if not path else f"go {path[0][0]} ({'->'.join(f'{d}:{n}' for d, n in path)})"
      if not have_sword and info.get("swords"):
        notes.append(f"Sword(S)@rm{rm}: {hint}")
      for _, _, is_open in info.get("exit_doors", []):
        if have_sword and is_open:
          notes.append(f"Exit(E_open)@rm{rm}: {hint}")
        elif not is_open:
          notes.append(f"Exit(E_closed)@rm{rm}: {hint}")
      if info.get("buttons"):
        notes.append(f"Button(B)@rm{rm}: {hint}")
    if not have_sword and self.guard_rooms:
      notes.append(f"Avoid Guard@rm[{','.join(str(r) for r in self.guard_rooms)}] while unarmed (current={current_room})")
    return notes

  def frontier_summary(self, current_room: int, have_sword: int | bool, per_room_stall_limit: int = 8) -> str:
    """Returns a concise fog-of-war summary with fair BFS frontier guidance."""
    visited = set(self._rooms)
    room_lines: list[str] = []
    for rm in sorted(visited):
      info = self._rooms[rm]
      exits: list[str] = []
      for d, dst in info["room_links"].items():
        if dst <= 0:
          continue
        if self._is_direction_blocked(rm, d):
          exits.append(f"{d}->{dst}(BLOCKED)")
        else:
          exits.append(f"{self._format_exit_dir(rm, d)}->{dst}({'seen' if dst in visited else 'NEW'})")
      fatal_tags = sorted(f"r{r}:{act}" for r_rm, r, act in self._fatal_pits if r_rm == rm)
      feat = self._format_room_features(info)
      if fatal_tags:
        feat = f"{feat} fatal=[{','.join(fatal_tags)}]" if feat != "none" else f"fatal=[{','.join(fatal_tags)}]"
      room_lines.append(
          f"  rm{rm}: exits=[{', '.join(exits) or 'none'}] "
          f"features=[{feat}] visits={self._visit_counts.get(rm, 0)}"
      )

    paths = self._bfs_visited(current_room, avoid_guard_rooms=not bool(have_sword))
    frontier_notes: list[str] = []
    for rm, path in sorted(paths.items(), key=lambda item: (len(item[1]), item[0])):
      unexp = self.unexplored_neighbors(rm)
      if not unexp:
        continue
      dirs = ",".join(
          f"{self._format_exit_dir(rm, d)}->{self._rooms[rm]['room_links'][d]}" for d in unexp
      )
      frontier_notes.append(
          f"here@rm{rm}: {dirs}" if not path
          else f"go {path[0][0]} (via {'->'.join(f'{d}:{n}' for d, n in path)}) -> rm{rm}[{dirs}]"
      )

    target_notes = self._format_targets(current_room, have_sword, paths)
    stall = (
        f"\nSTALL_WARNING: {self._turns_in_current_room}/{per_room_stall_limit} "
        f"turns in rm{current_room} — exit room or change row immediately!"
        if self._turns_in_current_room >= per_room_stall_limit else ""
    )
    return (
        f"fog_of_war: current_rm={current_room} room_turns={self._turns_in_current_room}/{per_room_stall_limit} "
        f"visited={sorted(visited)}\n"
        + "\n".join(room_lines)
        + f"\nfrontier_exits: {'; '.join(frontier_notes) or 'none'}"
        + f"\nknown_targets: {'; '.join(target_notes) or 'none'}{stall}"
    )
