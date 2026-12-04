"""Pure-stdlib feature extraction, trace logging, and augmentation for distillation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any

GRID_CHANNELS: tuple[str, ...] = (
    "_",
    ".",
    "W",
    "L",
    "s",
    "c",
    "G_closed",
    "G_open",
    "B",
    "S",
    "E",
    "H",
    "+",
    "-",
    "K",
    "G_live",
)

_CHANNEL_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(GRID_CHANNELS)
}

_DIRECT_TILE_CHANNELS: frozenset[str] = frozenset(
    {"_", ".", "W", "L", "s", "c", "B", "S", "E", "H", "+", "-"}
)

GOAL_TYPES: tuple[str, ...] = (
    "GO_LEFT",
    "GO_RIGHT",
    "GO_UP",
    "GO_DOWN",
    "PRESS_BUTTON",
    "PICKUP_SWORD",
    "DRINK_POTION",
    "FIGHT_GUARD",
    "ENTER_EXIT_DOOR",
    "FLEE_GUARD",
)

_GOAL_INDEX: dict[str, int] = {g: idx for idx, g in enumerate(GOAL_TYPES)}
_DIRS: frozenset[str] = frozenset({"left", "right", "up", "down"})

CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    *(f"goal_{g}" for g in GOAL_TYPES),
    "matches_bfs_target_dir",
    "dst_is_unvisited",
    "dst_visit_count_log",
    "is_uturn",
    "room_turns_norm",
    "goal_is_blocked",
    "have_sword",
    "closed_gate_in_room",
    "unpressed_button_in_room",
    "guard_alive_in_room",
    "hp_ratio",
    "has_big_life_potion",
    "has_small_red_potion",
    "has_exit_door_open",
    "dst_is_known_dead_end",
    "dst_leads_to_unvisited_frontier",
    "dst_leads_to_landmark",
    "edge_fail_or_death_rate",
    "in_n_room_cycle",
    "dst_entry_hazard",
)


def _is_guard_live(guard: Mapping[str, Any]) -> bool:
  """Returns whether the guard payload represents a live enemy."""
  if not isinstance(guard, Mapping) or not bool(guard.get("alive", False)):
    return False
  hp = int(guard.get("hp", 1) or 0)
  charid = int(guard.get("charid", 0) or 0)
  return hp > 0 or charid == 4


def _clamp_col(col: int) -> int:
  """Clamps a room column index to ``[0, 9]``."""
  if col < 0:
    return 0
  if col > 9:
    return 9
  return col


def extract_grid_tensor(state: Mapping[str, Any]) -> list[list[list[float]]]:
  """Extracts a ``[16][3][10]`` multi-hot spatial tensor from ``/state``.

  Args:
    state: Current room ``/state`` dictionary from SDLPoP.

  Returns:
    Nested list of shape ``[16][3][10]`` matching ``GRID_CHANNELS``.
  """
  tensor: list[list[list[float]]] = [
      [[0.0] * 10 for _ in range(3)] for _ in range(len(GRID_CHANNELS))
  ]
  grid = state.get("grid") or state.get("grid_overlay") or ()
  gates = state.get("gates", ()) or ()
  open_non_exit: set[tuple[int, int]] = set()
  closed_non_exit: set[tuple[int, int]] = set()
  for gate in gates:
    if not isinstance(gate, Mapping) or gate.get("type") == "exit_door":
      continue
    rc = (int(gate.get("row", -1)), int(gate.get("col", -1)))
    if gate.get("is_open"):
      open_non_exit.add(rc)
    else:
      closed_non_exit.add(rc)

  for r in range(min(3, len(grid))):
    row_str = str(grid[r])
    for c in range(min(10, len(row_str))):
      ch = row_str[c]
      if ch == "G":
        chan = "G_open" if (r, c) in open_non_exit else "G_closed"
      elif ch == "O":
        chan = "G_closed" if (r, c) in closed_non_exit else "G_open"
      elif ch in _DIRECT_TILE_CHANNELS:
        chan = ch
      elif ch == "F":
        chan = "+"
      elif ch == "~":
        chan = "-"
      else:
        chan = "."
      tensor[_CHANNEL_INDEX[chan]][r][c] = 1.0

  g_closed_idx = _CHANNEL_INDEX["G_closed"]
  g_open_idx = _CHANNEL_INDEX["G_open"]
  for r, c in open_non_exit:
    if 0 <= r < 3 and 0 <= c < 10:
      tensor[g_closed_idx][r][c] = 0.0
      tensor[g_open_idx][r][c] = 1.0
  for r, c in closed_non_exit:
    if 0 <= r < 3 and 0 <= c < 10:
      tensor[g_open_idx][r][c] = 0.0
      tensor[g_closed_idx][r][c] = 1.0

  kid = state.get("kid", {})
  if isinstance(kid, Mapping):
    kr = kid.get("row")
    kc = kid.get("col")
    if isinstance(kr, int) and isinstance(kc, int) and 0 <= kr < 3:
      tensor[_CHANNEL_INDEX["K"]][kr][_clamp_col(kc)] = 1.0

  room = int(state.get("drawn_room", 0) or 0)
  guard = state.get("guard", {})
  if isinstance(guard, Mapping) and _is_guard_live(guard):
    g_room = int(guard.get("room", 0) or 0)
    if room <= 0 or g_room == room:
      gr = guard.get("row")
      gc = guard.get("col")
      if isinstance(gr, int) and isinstance(gc, int) and 0 <= gr < 3:
        if 0 <= gc < 10:
          tensor[_CHANNEL_INDEX["G_live"]][gr][gc] = 1.0
        elif isinstance(guard.get("x"), int) and int(guard.get("x", 0)) > 0:
          est_col = _clamp_col((int(guard["x"]) - 58) // 14)
          tensor[_CHANNEL_INDEX["G_live"]][gr][est_col] = 1.0

  return tensor


def extract_candidate_features(
    state: Mapping[str, Any],
    fog: Any,
    goals: Mapping[str, str],
    entered_from: int | None = None,
    room_turns: int = 0,
    blocked_goals: Sequence[str] = (),
    recent_rooms: Sequence[int] = (),
) -> dict[str, list[float]]:
  """Extracts 30-dim numeric/boolean feature vectors for each legal goal.

  All features derive strictly from the current room ``state`` and the
  discovered fog-of-war ``fog`` (zero lookahead / zero cheating).

  Args:
    state: Current SDLPoP ``/state`` payload.
    fog: ``SimpleFogMap`` instance (or ``None``).
    goals: Legal candidate goals mapping ``goal_key -> description``.
    entered_from: Room ID from which the agent entered the current room.
    room_turns: Consecutive turns spent in the current room.
    blocked_goals: Sequence of goal keys currently marked blocked/failed.
    recent_rooms: Recent distinct room IDs visited during the episode.

  Returns:
    Dictionary mapping each goal key in ``goals`` to a 30-float feature list.
  """
  room = int(state.get("drawn_room", 0) or 0)
  links = state.get("room_links", {}) or {}
  grid_rows = [
      str(r) for r in (state.get("grid") or state.get("grid_overlay") or ())
  ]
  gates = state.get("gates", ()) or ()

  fog_rooms = getattr(fog, "rooms", {}) if fog is not None else {}
  visit_counts = getattr(fog, "visit_counts", {}) if fog is not None else {}
  pressed = getattr(fog, "pressed_buttons", set()) if fog is not None else set()
  noop_btns = getattr(fog, "noop_buttons", set()) if fog is not None else set()
  transitions = getattr(fog, "transitions", {}) if fog is not None else {}
  failed_goals_map = getattr(fog, "failed_goals", {}) if fog is not None else {}
  dead_end_fn = getattr(fog, "is_known_dead_end", None) if fog is not None else None
  frontier_fn = getattr(fog, "leads_to_unvisited", None) if fog is not None else None
  landmark_fn = getattr(fog, "leads_to_landmark", None) if fog is not None else None
  rec_fn = getattr(fog, "recommended_exit_dir", None) if fog is not None else None
  bfs_dir = str(rec_fn(state, entered_from) or "").upper() if callable(rec_fn) else ""
  kid_obj = state.get("kid", {})
  kid_row = int(kid_obj.get("row", 0)) if isinstance(kid_obj, Mapping) and isinstance(kid_obj.get("row"), int) else 0
  recent_window = tuple(int(r) for r in recent_rooms[-6:]) if recent_rooms else ()

  blocked_set = set(blocked_goals)
  have_sword = 1.0 if bool(state.get("have_sword")) else 0.0

  non_exit_gates = [
      g for g in gates if isinstance(g, Mapping) and g.get("type") != "exit_door"
  ]
  edge_str = str(state.get("left_edge_col", "")) + str(
      state.get("right_edge_col", "")
  )
  closed_gate_in_room = (
      1.0
      if (
          any(not g.get("is_open") for g in non_exit_gates)
          or (not non_exit_gates and any("G" in row for row in grid_rows))
          or "G" in edge_str
      )
      else 0.0
  )

  unpressed_button_in_room = (
      1.0
      if any(
          (room, r, c) not in pressed and (room, r, c) not in noop_btns
          for r, row_s in enumerate(grid_rows)
          for c, ch in enumerate(row_s)
          if ch == "B"
      )
      else 0.0
  )

  guard = state.get("guard", {})
  guard_alive_in_room = (
      1.0
      if (
          isinstance(guard, Mapping)
          and _is_guard_live(guard)
          and (room <= 0 or int(guard.get("room", 0) or 0) == room)
      )
      else 0.0
  )

  hp_curr = float(state.get("hitp_curr", 3) or 0)
  hp_max = max(1.0, float(state.get("hitp_max", 3) or 3))
  hp_ratio = min(1.0, max(0.0, hp_curr / hp_max))
  has_big_life_potion = 1.0 if any("H" in row for row in grid_rows) else 0.0
  has_small_red_potion = 1.0 if any("+" in row for row in grid_rows) else 0.0
  has_exit_door_open = (
      1.0
      if any(
          isinstance(g, Mapping)
          and g.get("type") == "exit_door"
          and g.get("is_open")
          for g in gates
      )
      else 0.0
  )
  room_turns_norm = min(1.0, max(0.0, float(room_turns) / 10.0))

  features: dict[str, list[float]] = {}
  num_goal_types = len(GOAL_TYPES)
  for goal in goals:
    vec = [0.0] * num_goal_types
    if goal in _GOAL_INDEX:
      vec[_GOAL_INDEX[goal]] = 1.0

    matches_bfs = 0.0
    dst_unvisited = 0.0
    dst_visit_log = 0.0
    is_uturn = 0.0
    dst_dead_end = 0.0
    dst_frontier = 0.0
    dst_landmark = 0.0
    edge_fail_rate = 0.0
    in_cycle = 0.0
    dst_hazard = 0.0
    fg_cnt = int(failed_goals_map.get((room, kid_row, goal), 0) or 0)
    if goal.startswith("GO_"):
      d_name = goal[3:].lower()
      if d_name in _DIRS:
        d_upper = d_name.upper()
        dst_rm = int(links.get(d_name, 0) or 0)
        if bfs_dir and d_upper == bfs_dir:
          matches_bfs = 1.0
        if dst_rm > 0:
          if dst_rm not in fog_rooms:
            dst_unvisited = 1.0
          dst_vc = float(visit_counts.get(dst_rm, 0) or 0)
          dst_visit_log = min(1.0, math.log1p(dst_vc) / 3.0)
          if entered_from is not None and dst_rm == entered_from:
            is_uturn = 1.0
          if callable(dead_end_fn):
            try:
              dst_dead_end = 1.0 if dead_end_fn(dst_rm, have_sword=bool(have_sword), exclude=room) else 0.0
            except TypeError:
              dst_dead_end = 1.0 if dead_end_fn(dst_rm, have_sword=bool(have_sword)) else 0.0
          if callable(frontier_fn):
            dst_frontier = 1.0 if frontier_fn(dst_rm, exclude=room) else 0.0
          if callable(landmark_fn):
            dst_landmark = 1.0 if landmark_fn(dst_rm, have_sword=bool(have_sword), exclude=room) else 0.0
          tr_info = transitions.get((room, kid_row, d_name), {})
          ok_cnt = int(tr_info.get("ok", 0) or 0)
          fail_cnt = int(tr_info.get("fail", 0) or 0) + int(tr_info.get("deaths", 0) or 0) + fg_cnt
          if ok_cnt + fail_cnt > 0:
            edge_fail_rate = min(1.0, float(fail_cnt) / float(ok_cnt + fail_cnt))
          if recent_window and dst_rm in recent_window:
            in_cycle = 1.0
          if bool(tr_info.get("entry_hazard", False)) or (
              dst_rm in fog_rooms
              and have_sword < 0.5
              and bool(fog_rooms[dst_rm].get("guard_alive", False))
          ):
            dst_hazard = 1.0
    elif fg_cnt > 0:
      edge_fail_rate = min(1.0, float(fg_cnt) / 3.0)

    goal_is_blocked = 1.0 if goal in blocked_set else 0.0
    vec.extend((
        matches_bfs,
        dst_unvisited,
        dst_visit_log,
        is_uturn,
        room_turns_norm,
        goal_is_blocked,
        have_sword,
        closed_gate_in_room,
        unpressed_button_in_room,
        guard_alive_in_room,
        hp_ratio,
        has_big_life_potion,
        has_small_red_potion,
        has_exit_door_open,
        dst_dead_end,
        dst_frontier,
        dst_landmark,
        edge_fail_rate,
        in_cycle,
        dst_hazard,
    ))
    features[goal] = vec
  return features


def _swap_lr_goal(goal: str) -> str:
  """Swaps ``GO_LEFT`` and ``GO_RIGHT`` goal keys."""
  if goal == "GO_LEFT":
    return "GO_RIGHT"
  if goal == "GO_RIGHT":
    return "GO_LEFT"
  return goal


def mirror_trace_record(record: Mapping[str, Any]) -> dict[str, Any]:
  """Horizontally flips a trace record for left/right symmetry augmentation.

  Reverses columns ``0..9`` of the ``16x3x10`` ``grid_tensor``, swaps
  ``GO_LEFT <-> GO_RIGHT`` candidate keys and one-hot features, and flips
  ``teacher_choice`` and ``teacher_probs``.

  Args:
    record: Trace dictionary containing ``grid_tensor``, ``candidate_features``,
      ``teacher_choice``, and ``teacher_probs``.

  Returns:
    New mirrored trace dictionary without mutating ``record``.
  """
  mirrored = dict(record)
  raw_grid = record.get("grid_tensor")
  if raw_grid is not None:
    mirrored["grid_tensor"] = [
        [list(reversed(row)) for row in channel] for channel in raw_grid
    ]

  raw_cands = record.get("candidate_features")
  if isinstance(raw_cands, Mapping):
    left_idx = _GOAL_INDEX["GO_LEFT"]
    right_idx = _GOAL_INDEX["GO_RIGHT"]
    new_cands: dict[str, list[float]] = {}
    for goal, vec in raw_cands.items():
      new_goal = _swap_lr_goal(str(goal))
      new_vec = [float(x) for x in vec]
      if len(new_vec) > right_idx:
        new_vec[left_idx], new_vec[right_idx] = (
            new_vec[right_idx],
            new_vec[left_idx],
        )
      new_cands[new_goal] = new_vec
    mirrored["candidate_features"] = new_cands

  if "teacher_choice" in record and record["teacher_choice"] is not None:
    mirrored["teacher_choice"] = _swap_lr_goal(str(record["teacher_choice"]))

  raw_probs = record.get("teacher_probs")
  if isinstance(raw_probs, Mapping):
    mirrored["teacher_probs"] = {
        _swap_lr_goal(str(k)): float(v) for k, v in raw_probs.items()
    }

  return mirrored


class TraceLogger:
  """Append-only JSONL logger for teacher decision traces."""

  def __init__(self, path: str | Path) -> None:
    """Initializes the logger and ensures parent directories exist."""
    self.path = Path(path)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    self._buffer: list[dict[str, Any]] = []

  def log(
      self,
      level: int,
      room: int,
      grid_tensor: Sequence[Sequence[Sequence[float]]],
      candidate_features: Mapping[str, Sequence[float]],
      teacher_choice: str,
      teacher_probs: Mapping[str, float],
      source: str,
      s2_override: bool = False,
      cleared: bool | None = None,
  ) -> dict[str, Any]:
    """Appends one decision trace record to the JSONL file."""
    record: dict[str, Any] = {
        "level": int(level),
        "room": int(room),
        "grid_tensor": [
            [[float(v) for v in row] for row in ch] for ch in grid_tensor
        ],
        "candidate_features": {
            str(k): [float(x) for x in vals]
            for k, vals in candidate_features.items()
        },
        "teacher_choice": str(teacher_choice),
        "teacher_probs": {
            str(k): float(v) for k, v in teacher_probs.items()
        },
        "source": str(source),
        "s2_override": bool(s2_override),
        "cleared": cleared if cleared is None else bool(cleared),
    }
    self.append_record(record)
    return record

  def append_record(self, record: Mapping[str, Any]) -> None:
    """Appends a pre-built trace dictionary to the JSONL file."""
    with self.path.open("a", encoding="utf-8") as handle:
      handle.write(json.dumps(dict(record), separators=(",", ":")) + "\n")

  def buffer_step(
      self,
      level: int,
      room: int,
      grid_tensor: Sequence[Sequence[Sequence[float]]],
      candidate_features: Mapping[str, Sequence[float]],
      teacher_choice: str,
      teacher_probs: Mapping[str, float],
      source: str,
      s2_override: bool = False,
  ) -> None:
    """Buffers a step in memory until episode outcome ``cleared`` is known."""
    self._buffer.append({
        "level": int(level),
        "room": int(room),
        "grid_tensor": [
            [[float(v) for v in row] for row in ch] for ch in grid_tensor
        ],
        "candidate_features": {
            str(k): [float(x) for x in vals]
            for k, vals in candidate_features.items()
        },
        "teacher_choice": str(teacher_choice),
        "teacher_probs": {
            str(k): float(v) for k, v in teacher_probs.items()
        },
        "source": str(source),
        "s2_override": bool(s2_override),
    })

  def flush_episode(self, cleared: bool) -> int:
    """Flushes all buffered episode records with ``cleared`` set."""
    if not self._buffer:
      return 0
    count = len(self._buffer)
    with self.path.open("a", encoding="utf-8") as handle:
      for item in self._buffer:
        item["cleared"] = bool(cleared)
        handle.write(json.dumps(item, separators=(",", ":")) + "\n")
    self._buffer.clear()
    return count
