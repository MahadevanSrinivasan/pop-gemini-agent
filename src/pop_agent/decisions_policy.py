"""Gemini Decisions API policy and closed-loop controller for SDLPoP."""

from collections.abc import Collection, Mapping, Sequence
from contextlib import nullcontext
import os
from pathlib import Path
import time
from typing import Any

from absl import logging
from dotenv import load_dotenv
from google import genai

from pop_agent.recorder import BackgroundFrameRecorder
from pop_agent.strategist import ExploredMap, StrategistPlanner, _instant_frontier_hint, is_noop_step, percentile, unarmed_guard_flee
from pop_agent.world_map import FogOfWarMap, find_climbable_ledges, find_tiles, has_visible_closed_gate, is_row_path_clear, pit_has_spikes_below, structural_blocked_actions, visible_vertical_links

ACTION_CRITERIA: dict[str, str] = {
    "walk_left": "Move left on current row (crosses room at col 0; picks up p on path).",
    "walk_right": "Move right on current row (crosses room at col 9; picks up p on path).",
    "step_to_edge_L": "Carefully step left up to a pit/gap or wall edge on the left.",
    "step_to_edge_R": "Carefully step right up to a pit/gap or wall edge on the right.",
    "climb_ledge_L": "Jump and climb up onto a ledge/button above on the left (row - 1).",
    "climb_ledge_R": "Jump and climb up onto a ledge/button above on the right (row - 1).",
    "running_jump_L": "Run and jump left across a wide pit/gap on the current row.",
    "running_jump_R": "Run and jump right across a wide pit/gap on the current row.",
    "standing_jump_L": "Stand and jump left over a 1-tile spike or pit gap without running.",
    "standing_jump_R": "Stand and jump right over a 1-tile spike or pit gap without running.",
    "safe_hang_drop_L": "Hang from left pit edge and drop safely one row down (row + 1).",
    "safe_hang_drop_R": "Hang from right pit edge and drop safely one row down (row + 1).",
    "pickup_sword": "Walk to visible sword (S) on current row and press LEFTSHIFT to pick it up.",
    "press_button": "Walk onto a visible switch button (B/b) on current row to open gates/exit_doors.",
    "fight_guard": "Fight alive guard on same room and row when have_sword=1.",
    "enter_exit_door": "Walk to and enter an open exit_door on the current room and row.",
}
ACTION_OPTIONS: tuple[str, ...] = tuple(ACTION_CRITERIA)
_INSTRUCTIONS = (
    "Select the single best next Prince of Persia action from the live room state, "
    "fog_of_war summary, and recent history. Avoid repeating stalled actions. "
    "Follow target_exit_dir when listed. "
    "Tiles: _=pit/empty, .=floor, W=wall, G=closed_gate, O=open_gate, b/B=switch button (use press_button), "
    "S=sword, p=potion, E=exit_door or guard, K=kid, ^=spikes. Use standing_jump_L/R "
    "over 1-tile spike/pit gaps, climb_ledge_L/R when climbable_ledges is listed above. "
    "If exit_door is closed, find and press B/b."
)
_SKILL_DISPATCH: dict[str, tuple[str, dict[str, Any]]] = {
    "step_to_edge_L": ("step_to_edge", {"dir": "L"}), "step_to_edge_R": ("step_to_edge", {"dir": "R"}),
    "climb_ledge_L": ("climb_ledge", {"dir": "L"}), "climb_ledge_R": ("climb_ledge", {"dir": "R"}),
    "running_jump_L": ("running_jump", {"dir": "L"}), "running_jump_R": ("running_jump", {"dir": "R"}),
    "standing_jump_L": ("standing_jump", {"dir": "L"}), "standing_jump_R": ("standing_jump", {"dir": "R"}),
    "safe_hang_drop_L": ("safe_hang_drop", {"dir": "L"}), "safe_hang_drop_R": ("safe_hang_drop", {"dir": "R"}),
    "fight_guard": ("fight_guard", {"max_sec": 10.0}),
}


def _is_deep_pit_col(grid: Sequence[str], row: int, below_str: str, col: int) -> bool:
  """Returns ``True`` if ``grid[row][col]`` drops 2+ rows or onto spikes."""
  if not (0 <= row < len(grid)) or not (0 <= col < len(grid[row])) or str(grid[row])[col] != "_":
    return False
  if row == 0:
    return (
        len(grid) >= 3
        and col < len(grid[1])
        and col < len(grid[2])
        and str(grid[1])[col] in ("_", "s")
        and str(grid[2])[col] in ("_", "s")
    )
  return row in (1, 2) and col < len(below_str) and below_str[col] in ("_", "s")


def _pit_width_hints(state: Mapping[str, Any]) -> str:
  """Returns factual 1-line pit/spike gap-width and deep-drop hints on Kid's current row."""
  kid, grid = state.get("kid", {}), state.get("grid", [])
  row, col = kid.get("row"), kid.get("col")
  if not isinstance(row, int) or not isinstance(col, int) or not (0 <= row < len(grid)):
    return ""
  row_str = str(grid[row])
  if len(row_str) < 10:
    return ""
  closed_gates = {
      int(g["col"]) for g in state.get("gates", []) if g.get("row") == row and not g.get("is_open")
  }
  hints: list[str] = []
  spike_pit_cols: list[int] = []
  deep_cols: list[int] = []
  below_str = (
      str(grid[row + 1]) if row == 1 and row + 1 < len(grid)
      else (str(state.get("below_top_row", "")) if row == 2 else "")
  )
  if row_str[col] == "_":
    if pit_has_spikes_below(state, col):
      spike_pit_cols.append(col)
    elif _is_deep_pit_col(grid, row, below_str, col):
      deep_cols.append(col)
  for label, dir_ch, step, edge_str in (
      ("pit_left", "L", -1, str(state.get("left_edge_col", ""))),
      ("pit_right", "R", 1, str(state.get("right_edge_col", ""))),
  ):
    c = col + step
    found_width_hint = False
    while 0 <= c < len(row_str):
      if row_str[c] == "W" or c in closed_gates:
        break
      if row_str[c] in ("_", "s"):
        if not found_width_hint:
          width, cc = 0, c
          while 0 <= cc < len(row_str) and row_str[cc] in ("_", "s"):
            width += 1; cc += step
          if (cc < 0 or cc >= len(row_str)) and len(edge_str) > row and edge_str[row] in ("_", "s"):
            width += 1
          hints.append(
              f"{label}=1_tile(use standing_jump_{dir_ch})"
              if width == 1 else f"{label}=2+_tiles(use running_jump_{dir_ch})"
          )
          found_width_hint = True
        if row_str[c] == "_":
          if pit_has_spikes_below(state, c):
            if c not in spike_pit_cols:
              spike_pit_cols.append(c)
          elif _is_deep_pit_col(grid, row, below_str, c) and c not in deep_cols:
            deep_cols.append(c)
      c += step
  left_edge = str(state.get("left_edge_col", ""))
  right_edge = str(state.get("right_edge_col", ""))
  if col == 0 and len(left_edge) > row and left_edge[row] in ("_", "s"):
    hints.append("border_pit_left=unknown_width(do NOT blind-jump/walk left!)")
  if col == 9 and len(right_edge) > row and right_edge[row] in ("_", "s"):
    hints.append("border_pit_right=unknown_width(do NOT blind-jump/walk right!)")
  for c in spike_pit_cols:
    hints.append(f"SPIKE_PIT_at_col={c}(LETHAL! DO NOT DROP — jump over!)")
  for c in deep_cols:
    hints.append(f"deep_pit_at_col={c}(use safe_hang_drop to survive drop!)")
  return " | ".join(hints)


def _drop_col_has_spikes_below(state: Mapping[str, Any], col: int) -> bool:
  """Returns ``True`` if dropping through ``col`` (``_`` or ``L``) hits spikes ``s``."""
  kid, grid = state.get("kid", {}), state.get("grid", [])
  row = kid.get("row")
  if not isinstance(row, int) or not (0 <= row < len(grid)) or col < 0:
    return False
  row_str = str(grid[row])
  if col >= len(row_str):
    return False
  if row_str[col] == "_":
    return pit_has_spikes_below(state, col)
  for r in range(row + 1, len(grid)):
    r_str = str(grid[r])
    if col >= len(r_str):
      return False
    ch = r_str[col]
    if ch == "s":
      return True
    if ch != "_":
      return False
  below = str(state.get("below_top_row", ""))
  return col < len(below) and below[col] == "s"


def _exit_down_hint(state: Mapping[str, Any], target_exit_dir: str, down_link: int) -> str:
  """Highlights a reachable loose floor ``L`` or safe ``_`` pit on Kid's row for ``DOWN``."""
  if target_exit_dir != "DOWN" or down_link <= 0:
    return ""
  kid, grid = state.get("kid", {}), state.get("grid", [])
  k_row, k_col = kid.get("row"), kid.get("col")
  if not isinstance(k_row, int) or not isinstance(k_col, int) or not (0 <= k_row < len(grid)):
    return ""
  if k_row != 2 and not (k_row < 2 and len(grid) > 2 and "L" in str(grid[2])):
    return ""
  row_str = str(grid[k_row])
  if not (0 <= k_col < len(row_str)):
    return ""
  closed_gates = {
      int(g["col"]) for g in state.get("gates", [])
      if g.get("row") == k_row and not g.get("is_open")
  }
  candidates = [
      c for c, ch in enumerate(row_str)
      if ch in ("L", "_")
      and not _drop_col_has_spikes_below(state, c)
      and all(
          row_str[i] not in ("W", "G", "_", "s") and i not in closed_gates
          for i in range(min(k_col, c) + 1, max(k_col, c))
      )
  ]
  if not candidates:
    return ""
  d_col = min(candidates, key=lambda c: (abs(c - k_col), 0 if row_str[c] == "L" else 1))
  if d_col < k_col:
    walk_dir = "left"
  elif d_col > k_col:
    walk_dir = "right"
  elif k_col > 0 and row_str[k_col - 1] not in ("W", "G"):
    walk_dir = "left"
  else:
    walk_dir = "right"
  return (
      f"EXIT_DOWN_ON_ROW: loose_floor/pit at col={d_col} — "
      f"walk_{walk_dir} onto col={d_col} (or safe_hang_drop) to drop into rm{down_link}!\n"
  )


def _oscillating_walk_actions(state: Mapping[str, Any], history: Sequence[tuple[Any, ...]]) -> set[str]:
  """Returns ``{'walk_left', 'walk_right'}`` if last 4 moves in same room/row stalled."""
  room, row = state.get("drawn_room"), state.get("kid", {}).get("row")
  if len(history) >= 4 and all(h[0] == room and h[2] == row and h[3] in ("walk_left", "walk_right") for h in history[-4:]):
    return {"walk_left", "walk_right"}
  return set()


def _immediate_repeat_press_button_blocked(
    state: Mapping[str, Any], history: Sequence[tuple[Any, ...]]
) -> set[str]:
  """Masks ``press_button`` if ``history[-1]`` on the same ``(room, row)`` was ``press_button``."""
  if not history:
    return set()
  last = history[-1]
  if (
      len(last) >= 4
      and last[0] == state.get("drawn_room")
      and last[2] == state.get("kid", {}).get("row")
      and last[3] == "press_button"
  ):
    return {"press_button"}
  return set()


def _stall_direction_blocked(target_exit_dir: str, turns_in_room: int) -> set[str]:
  """Masks vertical actions opposing ``target_exit_dir`` once stalled in a room."""
  if turns_in_room < 6:
    return set()
  if target_exit_dir == "DOWN":
    return {"climb_ledge_L", "climb_ledge_R"}
  if target_exit_dir == "UP":
    return {"safe_hang_drop_L", "safe_hang_drop_R"}
  return set()


_LEFT_SIDE_ACTIONS: frozenset[str] = frozenset({
    "walk_left",
    "step_to_edge_L",
    "climb_ledge_L",
    "running_jump_L",
    "standing_jump_L",
    "safe_hang_drop_L",
})
_RIGHT_SIDE_ACTIONS: frozenset[str] = frozenset({
    "walk_right",
    "step_to_edge_R",
    "climb_ledge_R",
    "running_jump_R",
    "standing_jump_R",
    "safe_hang_drop_R",
})
_LEFT_OPPOSITE_MASK: frozenset[str] = frozenset({
    "walk_right",
    "climb_ledge_R",
    "running_jump_R",
    "standing_jump_R",
    "step_to_edge_R",
})
_RIGHT_OPPOSITE_MASK: frozenset[str] = frozenset({
    "walk_left",
    "climb_ledge_L",
    "running_jump_L",
    "standing_jump_L",
    "step_to_edge_L",
})


def _open_timed_gate_blocked(
    state: Mapping[str, Any],
    guard_rooms: Sequence[int],
    already_blocked: Collection[str],
) -> set[str]:
  """Masks opposite-direction actions when a border edge has an open gate ``'O'``."""
  unarmed = not bool(state.get("have_sword"))
  guard_set = {int(r) for r in guard_rooms}
  links = state.get("room_links", {})
  left_dst = int(links.get("left", 0) or 0)
  right_dst = int(links.get("right", 0) or 0)
  left_open = "O" in str(state.get("left_edge_col", "")) and not (
      unarmed and left_dst in guard_set
  )
  right_open = "O" in str(state.get("right_edge_col", "")) and not (
      unarmed and right_dst in guard_set
  )
  blocked_set = set(already_blocked)
  if left_open and not right_open and not _LEFT_SIDE_ACTIONS.issubset(blocked_set):
    return set(_LEFT_OPPOSITE_MASK)
  if right_open and not left_open and not _RIGHT_SIDE_ACTIONS.issubset(blocked_set):
    return set(_RIGHT_OPPOSITE_MASK)
  return set()


def _ping_pong_blocked_actions(
    state: Mapping[str, Any],
    room_trace: Sequence[int],
) -> set[str]:
  """Masks direct walk back into ``A`` when ``room_trace[-4:]`` is ``[A, B, A, B]``."""
  if len(room_trace) < 4:
    return set()
  a, b, a2, b2 = room_trace[-4:]
  room = int(state.get("drawn_room", 0) or 0)
  if a != a2 or b != b2 or a == b or room != b:
    return set()
  links = state.get("room_links", {})
  masked: set[str] = set()
  if int(links.get("right", 0) or 0) == a:
    masked.add("walk_right")
  if int(links.get("left", 0) or 0) == a:
    masked.add("walk_left")
  return masked


def _non_lethal_options(state: Mapping[str, Any], masked_toward: set[str] = frozenset()) -> list[str]:
  """Returns non-lethal actions given sword state and guard flee direction."""
  have_sword = bool(state.get("have_sword"))
  return [k for k in ACTION_OPTIONS if (have_sword or k != "fight_guard") and k not in masked_toward]


_MOVEMENT_ACTIONS: frozenset[str] = frozenset({
    "walk_left",
    "walk_right",
    "step_to_edge_L",
    "step_to_edge_R",
    "running_jump_L",
    "running_jump_R",
    "standing_jump_L",
    "standing_jump_R",
    "safe_hang_drop_L",
    "safe_hang_drop_R",
})


def _is_fatal_movement_death(death_state: Mapping[str, Any], action: str) -> bool:
  """Returns True if ``action`` caused a non-guard (fall/hazard) death."""
  if action not in _MOVEMENT_ACTIONS:
    return False
  guard = death_state.get("guard", {})
  kid = death_state.get("kid", {})
  death_room = int(death_state.get("drawn_room", 0) or 0)
  if (
      guard.get("alive")
      and int(guard.get("room", 0) or 0) == death_room
      and guard.get("row") == kid.get("row")
  ):
    return False
  return True


def _gate_signature(state: Mapping[str, Any]) -> tuple[tuple[tuple[Any, Any, bool], ...], str, str]:
  """Returns a comparable signature of visible room gates and room border edges."""
  return (
      tuple((g.get("row"), g.get("col"), bool(g.get("is_open"))) for g in state.get("gates", [])),
      str(state.get("left_edge_col", "")),
      str(state.get("right_edge_col", "")),
  )


def _did_open_visible_gate(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
  """Returns True if any visible room gate or border gate transitioned from closed to open."""
  before_open = {
      (g.get("row"), g.get("col"))
      for g in before.get("gates", [])
      if g.get("is_open")
  }
  for g in after.get("gates", []):
    if g.get("is_open") and (g.get("row"), g.get("col")) not in before_open:
      return True
  for edge_key in ("left_edge_col", "right_edge_col"):
    for b_ch, a_ch in zip(str(before.get(edge_key, "")), str(after.get(edge_key, ""))):
      if b_ch == "G" and a_ch != "G":
        return True
  return False


class DecisionsPolicy:
  """Queries Gemini Decisions API to select Prince of Persia actions."""

  def __init__(self, client: Any | None = None, model: str = "gemini-decision-1", api_key: str | None = None) -> None:
    """Initializes the policy with a GenAI client or ``GEMINI_API_KEY``."""
    self._model = model
    if client is not None:
      self._client = client; return
    env_file = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(dotenv_path=env_file if env_file.is_file() else None)
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key:
      raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")
    self._client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})

  @property
  def model(self) -> str:
    """Returns the configured Decisions API model identifier."""
    return self._model

  @property
  def client(self) -> Any:
    """Returns the underlying GenAI client instance."""
    return self._client

  def format_state(
      self, state: Mapping[str, Any], visited_rooms: Sequence[int] | set[int],
      history: Sequence[tuple[Any, ...]], subgoal: str = "",
      guard_rooms: Sequence[int] = (), frontier_summary: str = "",
      pressed_buttons: Collection[tuple[int, int, int]] = (),
      noop_buttons: Collection[tuple[int, int, int]] = (),
      target_exit_dir: str = "",
  ) -> str:
    """Formats live SDLPoP telemetry into a compact prompt string."""
    kid, guard, links = state.get("kid", {}), state.get("guard", {}), state.get("room_links", {})
    room = int(state.get("drawn_room", 0) or 0)
    noop_set = set(noop_buttons)
    suppress_pressed = noop_set if has_visible_closed_gate(state) else (set(pressed_buttons) | noop_set)
    gates = [f"({g.get('type')} c={g.get('col')} r={g.get('row')} open={g.get('is_open')})" for g in state.get("gates", [])]
    doors = [f"(c={g.get('col')} r={g.get('row')} open={g.get('is_open')})" for g in state.get("gates", []) if g.get("type") == "exit_door"]
    buttons = [
        f"(r={r} c={c} pressed)" if (room, r, c) in suppress_pressed else f"(r={r} c={c})"
        for r, c in find_tiles(state, "Bb")
    ]
    swords = [f"(r={r} c={c})" for r, c in find_tiles(state, "S")]
    ledges = find_climbable_ledges(state)
    overlay = "\n".join(f"r{i}:{r}" for i, r in enumerate(state.get("grid_overlay", [])))
    hist = "; ".join(f"rm{h[0]} c{h[1]}r{h[2]}:{h[3]}->{h[4]}" for h in history[-6:])
    visited = ",".join(str(r) for r in sorted(set(visited_rooms)))
    subgoal_line = f"strategist_subgoal: {subgoal}\n" if subgoal else ""
    target_dir_line = f"target_exit_dir: {target_exit_dir}\n" if target_exit_dir else ""
    frontier_line = f"{frontier_summary}\n" if frontier_summary else ""
    unarmed_note = ""
    if int(state.get("have_sword", 0)) == 0:
      unarmed_note = "\nUNARMED: must find and pick up sword (S) before fighting guards!"
      if guard_rooms:
        g_str = ",".join(str(r) for r in guard_rooms)
        unarmed_note += f" Room {g_str} has an armed guard — do NOT enter Room {g_str} until have_sword == 1; explore unexplored exits!"
    unpressed_row_btns: list[int] = []
    grid = state.get("grid", [])
    k_row, k_col = kid.get("row"), kid.get("col")
    immediate_repeat_btn = bool(_immediate_repeat_press_button_blocked(state, history))
    if (
        not immediate_repeat_btn
        and isinstance(k_row, int)
        and isinstance(k_col, int)
        and 0 <= k_row < len(grid)
    ):
      k_row_str = str(grid[k_row])
      unpressed_row_btns = [
          c for r, c in find_tiles(state, "B")
          if r == k_row
          and (room, k_row, c) not in suppress_pressed
          and is_row_path_clear(k_row_str, k_col, c)
      ]
    unpressed_btn_line = ""
    if unpressed_row_btns:
      b_col = min(unpressed_row_btns, key=lambda c: abs(c - k_col))
      unpressed_btn_line = (
          f"UNPRESSED_BUTTON_ON_ROW: (r={k_row} c={b_col}) — "
          "use press_button now to open gates/exit_doors before leaving!\n"
      )
    closed_border: list[str] = []
    open_border: list[str] = []
    for side, edge_key in (("left", "left_edge_col"), ("right", "right_edge_col")):
      edge_str = str(state.get(edge_key, ""))
      dst_rm = int(links.get(side, 0) or 0)
      for r_idx, ch in enumerate(edge_str):
        if ch == "G":
          closed_border.append(
              f"{side}(r={r_idx})->rm{dst_rm} [CLOSED — find & press button B to open!]"
          )
        elif ch == "O":
          open_border.append(
              f"{side}(r={r_idx})->rm{dst_rm} [OPEN NOW — move {side} immediately before it closes!]"
          )
    closed_border_line = (
        f"closed_border_gates: {'; '.join(closed_border)}\n" if closed_border else ""
    )
    open_border_line = (
        f"open_border_gates: {'; '.join(open_border)}\n" if open_border else ""
    )
    at_open_exits: list[str] = []
    if isinstance(k_row, int) and isinstance(k_col, int) and 0 <= k_row < len(grid):
      k_row_str = str(grid[k_row])
      guard_set = {int(r) for r in guard_rooms}
      unarmed = int(state.get("have_sword", 0) or 0) == 0
      left_dst = int(links.get("left", 0) or 0)
      left_edge = str(state.get("left_edge_col", ""))
      if (
          k_col == 0
          and left_dst > 0
          and not (unarmed and left_dst in guard_set)
          and len(k_row_str) > 0
          and k_row_str[0] not in ("W", "G", "_", "s")
          and (len(left_edge) <= k_row or left_edge[k_row] not in ("W", "G", "_", "s"))
      ):
        at_open_exits.append(f"AT_OPEN_LEFT_EXIT: use walk_left now to enter rm{left_dst}!")
      right_dst = int(links.get("right", 0) or 0)
      right_edge = str(state.get("right_edge_col", ""))
      if (
          k_col == 9
          and right_dst > 0
          and not (unarmed and right_dst in guard_set)
          and len(k_row_str) > 9
          and k_row_str[9] not in ("W", "G", "_", "s")
          and (len(right_edge) <= k_row or right_edge[k_row] not in ("W", "G", "_", "s"))
      ):
        at_open_exits.append(f"AT_OPEN_RIGHT_EXIT: use walk_right now to enter rm{right_dst}!")
    at_open_exit_line = ("\n".join(at_open_exits) + "\n") if at_open_exits else ""
    pit_hints = _pit_width_hints(state)
    pit_line = f"pit_hints: {pit_hints}\n" if pit_hints else ""
    up_link, down_link = visible_vertical_links(state)
    exit_down_line = _exit_down_hint(state, target_exit_dir, down_link)
    return (
        f"{subgoal_line}{target_dir_line}{frontier_line}level={state.get('level')} room={state.get('drawn_room')} visited=[{visited}]\n"
        f"kid: c={kid.get('col')} r={kid.get('row')} x={kid.get('x')} dir={kid.get('dir')} hp={state.get('hitp_curr')} "
        f"have_sword={state.get('have_sword')} sword={kid.get('sword')} alive={kid.get('alive')}{unarmed_note}\n"
        f"guard: rm={guard.get('room')} c={guard.get('col')} r={guard.get('row')} x={guard.get('x')} hp={guard.get('hp')} alive={guard.get('alive')}\n"
        f"exit_doors: {', '.join(doors) if doors else 'none'} | buttons: {', '.join(buttons) if buttons else 'none'} | swords: {', '.join(swords) if swords else 'none'}\n"
        f"{unpressed_btn_line}{closed_border_line}{open_border_line}{at_open_exit_line}{exit_down_line}"
        f"climbable_ledges: {', '.join(ledges) if ledges else 'none'}\n{pit_line}"
        f"gates: {', '.join(gates) if gates else 'none'} | links: L={links.get('left')} R={links.get('right')} U={up_link} D={down_link} above_bottom={state.get('above_bottom_row', '')} below_top={state.get('below_top_row', '')} left_edge={state.get('left_edge_col', '')} right_edge={state.get('right_edge_col', '')}\n"
        f"grid_overlay:\n{overlay}\nhistory: {hist or 'none'}"
    )

  def decide(
      self, state: Mapping[str, Any], visited_rooms: Sequence[int] | set[int],
      history: Sequence[tuple[Any, ...]], subgoal: str = "",
      guard_rooms: Sequence[int] = (), extra_blocked: set[str] | frozenset[str] = frozenset(),
      frontier_summary: str = "",
      pressed_buttons: Collection[tuple[int, int, int]] = (),
      noop_buttons: Collection[tuple[int, int, int]] = (),
      target_exit_dir: str = "",
      turns_in_room: int = 0,
      room_trace: Sequence[int] = (),
  ) -> tuple[str, float, float, dict[str, float]]:
    """Queries Decisions API (when >=2 criteria) and returns ``(action, conf, ms, probs)``."""
    repeat_btn_blocked = _immediate_repeat_press_button_blocked(state, history)
    stall_dir_blocked = _stall_direction_blocked(target_exit_dir, turns_in_room)
    ping_pong_blocked = _ping_pong_blocked_actions(state, room_trace)
    blocked = (
        _oscillating_walk_actions(state, history)
        | repeat_btn_blocked
        | stall_dir_blocked
        | ping_pong_blocked
        | structural_blocked_actions(
            state, guard_rooms, pressed_buttons=pressed_buttons, noop_buttons=noop_buttons,
            target_exit_dir=target_exit_dir,
        )
        | set(extra_blocked)
    )
    if not state.get("have_sword"): blocked.add("fight_guard")
    blocked |= _open_timed_gate_blocked(state, guard_rooms, blocked)
    flee = unarmed_guard_flee(state, ACTION_OPTIONS)
    masked_toward: set[str] = set()
    if flee is not None:
      flee_walk, masked_toward = flee
      blocked = (blocked | masked_toward) - {flee_walk}
      criteria = (
          {flee_walk: f"URGENT FLEE: Armed guard ahead while unarmed; flee {flee_walk} immediately!"}
          if flee_walk not in extra_blocked else {k: v for k, v in ACTION_CRITERIA.items() if k not in blocked}
      )
    else:
      criteria = {k: v for k, v in ACTION_CRITERIA.items() if k not in blocked}
    if not criteria:
      struct_blocked = structural_blocked_actions(
          state, guard_rooms, pressed_buttons=pressed_buttons, noop_buttons=noop_buttons,
          target_exit_dir=target_exit_dir,
      ) | repeat_btn_blocked
      fallback = _non_lethal_options(
          state, masked_toward | struct_blocked | stall_dir_blocked | set(extra_blocked)
      )
      if not fallback:
        fallback = _non_lethal_options(state, masked_toward | struct_blocked | stall_dir_blocked)
      if not fallback:
        fallback = _non_lethal_options(state, masked_toward | struct_blocked)
      criteria = {k: ACTION_CRITERIA[k] for k in fallback}
    if len(criteria) == 1:
      only = next(iter(criteria)); return only, 1.0, 0.0, {only: 1.0}
    prompt = self.format_state(
        state, visited_rooms, history, subgoal=subgoal, guard_rooms=guard_rooms,
        frontier_summary=frontier_summary, pressed_buttons=pressed_buttons,
        noop_buttons=noop_buttons, target_exit_dir=target_exit_dir,
    )
    t0 = time.monotonic()
    response = self._client.decisions.create(
        model=self._model, input=prompt,
        questions={"action": {"type": "choice", "instructions": _INSTRUCTIONS, "criteria": criteria}},
    )
    latency_ms = (time.monotonic() - t0) * 1000.0
    answers = getattr(response, "answers", None) or (response.get("answers") if isinstance(response, Mapping) else None)
    if not answers or "action" not in answers: raise RuntimeError("Decisions API response missing 'action' answer.")
    ans = answers["action"]
    choice = str(ans["choice"] if isinstance(ans, Mapping) else ans.choice)
    conf = float(ans["confidence"] if isinstance(ans, Mapping) else ans.confidence)
    raw_probs = ans.get("probabilities", {}) if isinstance(ans, Mapping) else (getattr(ans, "probabilities", {}) or {})
    probs = {str(k): float(v) for k, v in raw_probs.items()}
    if choice not in criteria:
      cands = [(k, v) for k, v in probs.items() if k in criteria]
      choice, conf = max(cands, key=lambda x: x[1]) if cands else (next(iter(criteria)), 1.0)
    return choice, conf, latency_ms, probs


def _find_pickup_col(state: Mapping[str, Any], dir_str: str) -> int | None:
  """Returns column of nearest reachable sword ('S') or potion ('p') on Kid's row in ``dir_str``."""
  kid, grid = state.get("kid", {}), state.get("grid", [])
  row, col = kid.get("row"), kid.get("col")
  if not isinstance(row, int) or not isinstance(col, int) or not (0 <= row < len(grid)): return None
  row_str, step = grid[row], (-1 if dir_str == "L" else 1)
  for c in range(max(0, min(col, len(row_str) - 1)), -1 if step < 0 else len(row_str), step):
    if c != col and row_str[c] in ("_", "s"):
      return None
    if row_str[c] == "p" or (row_str[c] == "S" and not state.get("have_sword")): return c
  return None


def _find_exit_door_col(state: Mapping[str, Any], row: int) -> tuple[int | None, bool]:
  """Returns ``(col, is_open)`` for an exit door on ``row``, or ``(None, False)``."""
  doors = [g for g in state.get("gates", []) if g.get("type") == "exit_door" and g.get("row") == row]
  if doors:
    primary = next((d for d in doors if d.get("tile_id") == 16), doors[0])
    return int(primary["col"]), bool(primary.get("is_open"))
  grid = state.get("grid", [])
  return (grid[row].index("E"), True) if 0 <= row < len(grid) and "E" in grid[row] else (None, False)


def execute_action(
    bridge: Any,
    action: str,
    state: Mapping[str, Any],
    guard_rooms: Sequence[int] = (),
) -> str:
  """Executes one action via ``bridge`` and returns a compact outcome string."""
  kid, grid = state.get("kid", {}), state.get("grid", [])
  col, row = int(kid.get("col", 0)), int(kid.get("row", 0))
  row_str = str(grid[row]) if 0 <= row < len(grid) else ""
  if action in ("walk_left", "walk_right"):
    dir_str = "L" if action == "walk_left" else "R"
    item_col = _find_pickup_col(state, dir_str)
    if item_col is not None:
      if col != item_col: bridge.send_skill("walk_to", col=item_col)
      bridge.send_macro("pickup"); return f"pickup_col_{item_col}"
    guard_set = {int(r) for r in guard_rooms}
    links = state.get("room_links", {})
    link_key = "left" if dir_str == "L" else "right"
    blocked_guard_link = not state.get("have_sword") and int(links.get(link_key, 0) or 0) in guard_set
    if blocked_guard_link and ((dir_str == "R" and col >= 5) or (dir_str == "L" and col <= 4)):
      return f"blocked:guard_room_{link_key}"
    if not blocked_guard_link and ((dir_str == "L" and col <= 1) or (dir_str == "R" and col >= 8)):
      guard, room = state.get("guard", {}), int(state.get("drawn_room", 0) or 0)
      same_row_guard = bool(guard.get("alive")) and int(guard.get("room", 0) or 0) == room and guard.get("row") == row
      if kid.get("sword") == 2 and not same_row_guard: bridge.send_macro("sheathe")
      cross_col = -1 if dir_str == "L" else 10
      res = bridge.send_skill("walk_to", col=cross_col); return f"{res.get('status')}:{res.get('reason')}"
    boundary = (4 if dir_str == "R" else 5) if blocked_guard_link else (0 if dir_str == "L" else 9)
    res = bridge.send_skill("walk_to", col=boundary); return f"{res.get('status')}:{res.get('reason')}"
  if action == "pickup_sword":
    swords = [c for r, c in find_tiles(state, "S") if r == row]
    if not swords: return "no_sword_on_row"
    reachable = [c for c in swords if is_row_path_clear(row_str, col, c)]
    if not reachable: return "blocked:hazard_between_kid_and_sword"
    s_col = min(reachable, key=lambda c: abs(c - col))
    if col != s_col:
      res = bridge.send_skill("walk_to", col=s_col)
      if isinstance(res, Mapping) and res.get("status") not in ("ok", "reached", None):
        return f"{res.get('status')}:{res.get('reason')}"
    bridge.send_macro("pickup"); return f"picked_up_sword_col_{s_col}"
  if action == "press_button":
    open_btns = [c for r, c in find_tiles(state, "B") if r == row]
    close_btns = [c for r, c in find_tiles(state, "b") if r == row]
    if not open_btns and not close_btns: return "no_button_on_row"
    btns = (
        [c for c in open_btns if is_row_path_clear(row_str, col, c)]
        or [c for c in close_btns if is_row_path_clear(row_str, col, c)]
    )
    if not btns: return "blocked:hazard_between_kid_and_button"
    b_col = min(btns, key=lambda c: abs(c - col))
    if col != b_col:
      res = bridge.send_skill("walk_to", col=b_col)
      if isinstance(res, Mapping) and res.get("status") not in ("ok", "reached", None):
        return f"{res.get('status')}:{res.get('reason')}"
    return f"pressed_button_col_{b_col}"
  if action in _SKILL_DISPATCH:
    skill_name, kwargs = _SKILL_DISPATCH[action]
    res = bridge.send_skill(skill_name, **kwargs); return f"{res.get('status')}:{res.get('reason')}"
  if action == "enter_exit_door":
    exit_col, is_open = _find_exit_door_col(state, row)
    if exit_col is None or not is_open: return "no_exit_door_on_row" if exit_col is None else "exit_door_closed"
    if not is_row_path_clear(row_str, col, exit_col): return "blocked:hazard_between_kid_and_exit"
    if col != exit_col:
      res = bridge.send_skill("walk_to", col=exit_col)
      if isinstance(res, Mapping) and res.get("status") not in ("ok", "reached", None):
        return f"{res.get('status')}:{res.get('reason')}"
    bridge.send_events([{"key": "UP", "down": True}, {"sleep": 0.25}, {"key": "UP", "down": False}])
    time.sleep(1.5)
    bridge.send_events([{"key": "SPACE", "down": True}, {"sleep": 0.10}, {"key": "SPACE", "down": False}])
    time.sleep(0.5); return "entered_exit_door"
  raise ValueError(f"Unsupported action: {action!r}")


def run_decisions_loop(
    bridge: Any, policy: DecisionsPolicy, max_turns: int = 80,
    record_dir: str | Path | None = None, planner: StrategistPlanner | None = None,
) -> dict[str, Any]:
  """Runs the closed-loop Gemini Decisions player against ``bridge``."""
  init_state = bridge.get_state()
  start_level, have_sword_start = int(init_state.get("level", 1)), int(init_state.get("have_sword", 0))
  have_sword_end, explored_map, world_map = have_sword_start, ExploredMap(), FogOfWarMap()
  extra_visited, history, latencies_ms, planner_lats_ms, samples = set(), [], [], [], []
  deaths, guards_defeated, turns_run, cleared = 0, 0, 0, False
  subgoal, last_plan_turn, prev_room, prev_sword, prev_gates, died_flag = "", 0, None, None, None, False
  strategist_skip_turns = 0
  last_launch: tuple[int, int, str] | None = None
  blocked_actions: dict[tuple[int, int], set[str]] = {}
  seen_rooms_trace: set[int] = set()
  room_trace: list[int] = []
  ping_pong_turns = 0
  ping_pong_room: int | None = None
  base_url = getattr(bridge, "base_url", None)
  rec_url = base_url if isinstance(base_url, str) and base_url else "http://192.168.86.57:8765"
  with (BackgroundFrameRecorder(rec_url, record_dir) if record_dir else nullcontext()) as rec:
    for turn in range(1, max_turns + 1):
      state = bridge.get_state(); have_sword_end = int(state.get("have_sword", have_sword_end))
      if int(state.get("level", start_level)) > start_level: cleared = True; break
      room, kid = int(state.get("drawn_room", 0)), state.get("kid", {})
      if not kid.get("alive", True):
        deaths += 1; died_flag = True; strategist_skip_turns = 0; explored_map.update(state, died=True); world_map.observe(state, died=True); blocked_actions.clear()
        room_trace.clear(); ping_pong_turns = 0; ping_pong_room = None
        if last_launch is not None and _is_fatal_movement_death(state, last_launch[2]):
          world_map.record_fatal_action(*last_launch)
        last_launch = None
        logging.warning("Kid died in rm=%d (deaths=%d); restarting level.", room, deaths)
        time.sleep(1.2); bridge.send_macro("restart_level"); time.sleep(0.8)
        world_map.reset_dynamic_state()
        history.append((room, kid.get("col"), kid.get("row"), "restart", "kid_died")); continue
      is_new_room = room > 0 and room not in seen_rooms_trace
      if room > 0:
        seen_rooms_trace.add(room)
      sword_changed = prev_sword is not None and have_sword_end != prev_sword
      if sword_changed or is_new_room:
        room_trace = [room] if room > 0 else []
        ping_pong_turns = 0
        ping_pong_room = None
      elif room > 0 and (not room_trace or room != room_trace[-1]):
        room_trace.append(room)
        if (
            len(room_trace) >= 4
            and room_trace[-4] == room_trace[-2]
            and room_trace[-3] == room_trace[-1]
            and room_trace[-4] != room_trace[-3]
        ):
          ping_pong_turns = 4
          ping_pong_room = room
        elif ping_pong_room is not None and room != ping_pong_room:
          ping_pong_turns = 0
          ping_pong_room = None
      explored_map.update(state, died=False); world_map.observe(state, died=False)
      gate_sig = _gate_signature(state)
      gate_changed = prev_gates is not None and gate_sig != prev_gates
      if gate_changed and room == prev_room:
        world_map.clear_room_exit_blocks(room)
        if history and len(history[-1]) >= 4 and history[-1][3] == "press_button":
          strategist_skip_turns = 3
      frontier_text = world_map.frontier_summary(room, have_sword_end)
      target_exit_dir = world_map.recommended_exit_dir(room, have_sword_end)
      if strategist_skip_turns > 0:
        strategist_skip_turns -= 1
        if planner is not None:
          subgoal = _instant_frontier_hint(frontier_text)
      elif planner is not None and planner.should_replan(turn, state, prev_room, prev_sword, died_flag, history, last_plan_turn, turns_in_room=world_map.turns_in_current_room, gate_changed=gate_changed):
        subgoal, p_lat = planner.plan(state, explored_map, history, frontier_summary=frontier_text)
        planner_lats_ms.append(p_lat); last_plan_turn = turn; died_flag = False
        logging.info("Strategist [%s] (%.1fms): %s", planner.model, p_lat, subgoal)
      prev_room, prev_sword, prev_gates = room, have_sword_end, gate_sig
      cur_rr = (room, int(kid.get("row", 0)))
      cur_pos, pre_x = (room, int(kid.get("row", 0)), int(kid.get("col", 0))), int(kid.get("x", 0))
      fatal_blocked = world_map.fatal_actions_for(room, cur_rr[1])
      stall_dir_blocked = _stall_direction_blocked(
          target_exit_dir, world_map.turns_in_current_room
      )
      active_trace = room_trace if ping_pong_turns > 0 else ()
      ping_pong_blocked = _ping_pong_blocked_actions(state, active_trace)
      base_blocked = (
          _oscillating_walk_actions(state, history)
          | _immediate_repeat_press_button_blocked(state, history)
          | stall_dir_blocked
          | ping_pong_blocked
          | structural_blocked_actions(
              state, world_map.guard_rooms, pressed_buttons=world_map.pressed_buttons, noop_buttons=world_map.noop_buttons,
              target_exit_dir=target_exit_dir,
          )
          | blocked_actions.get(cur_rr, set())
          | fatal_blocked
      )
      open_gate_blocked = _open_timed_gate_blocked(state, world_map.guard_rooms, base_blocked)
      avail = set(_non_lethal_options(state)) - base_blocked - open_gate_blocked
      if not avail:
        blocked_actions.pop(cur_rr, None)
      extra_blocked = blocked_actions.get(cur_rr, set()) | fatal_blocked
      action, conf, lat_ms, _ = policy.decide(
          state, world_map.visited_rooms, history, subgoal=subgoal, guard_rooms=world_map.guard_rooms,
          extra_blocked=extra_blocked, frontier_summary=frontier_text, pressed_buttons=world_map.pressed_buttons,
          noop_buttons=world_map.noop_buttons, target_exit_dir=target_exit_dir,
          turns_in_room=world_map.turns_in_current_room,
          room_trace=active_trace,
      )
      latencies_ms.append(lat_ms)
      if len(samples) < 10: samples.append({"turn": turn, "room": room, "action": action, "confidence": round(conf, 4), "latency_ms": round(lat_ms, 1)})
      last_launch = (room, cur_rr[1], action)
      status = execute_action(bridge, action, state, guard_rooms=world_map.guard_rooms); guards_defeated += int(status == "ok:guard_defeated")
      col_val, row_val = int(kid.get("col", 0)), cur_rr[1]
      if action == "press_button" and "pressed_button" in status:
        world_map.clear_all_exit_blocks()
      if status == "stopped:wall_blocked" and action in ("walk_left", "walk_right"):
        edge_dir = "left" if action == "walk_left" else "right"
        edge_marker = "left_edge" if edge_dir == "left" else "right_edge"
        if not any(edge_marker in ledge for ledge in find_climbable_ledges(state)):
          world_map.mark_exit_blocked(room, row_val, edge_dir)
      elif status == "failed:no_climbable_ledge":
        if action == "climb_ledge_L" and col_val == 0:
          world_map.mark_exit_blocked(room, row_val, "left")
        elif action == "climb_ledge_R" and col_val == 9:
          world_map.mark_exit_blocked(room, row_val, "right")
      history.append((room, kid.get("col"), kid.get("row"), action, status)); turns_run = turn
      logging.info("Turn %d rm=%d c=%s r=%s -> %s (%.3f, %.1fms) => %s", turn, room, kid.get("col"), kid.get("row"), action, conf, lat_ms, status)
      post = bridge.get_state(); have_sword_end = int(post.get("have_sword", have_sword_end))
      if int(post.get("level", start_level)) > start_level: cleared = True; break
      if action == "press_button" and status.startswith("pressed_button_col_"):
        b_col = int(status.removeprefix("pressed_button_col_"))
        opened_gate = int(post.get("drawn_room", room) or room) != room or _did_open_visible_gate(state, post)
        world_map.record_button_pressed(room, row_val, b_col, opened_gate=opened_gate)
      post_kid = post.get("kid", {})
      post_rr = (int(post.get("drawn_room", room)), int(post_kid.get("row", 0)))
      post_pos = (post_rr[0], post_rr[1], int(post_kid.get("col", 0)))
      if action in ("running_jump_L", "running_jump_R"):
        edge_dir = "left" if action == "running_jump_L" else "right"
        edge_str = str(state.get("left_edge_col" if edge_dir == "left" else "right_edge_col", ""))
        if (
            ("jumped_dropped_row" in status or post_rr[0] == room)
            and len(edge_str) > row_val
            and edge_str[row_val] == "G"
        ):
          world_map.mark_exit_blocked(room, row_val, edge_dir)
      status_lower = status.lower()
      is_failed_status = (
          (status_lower.startswith("failed:") and status_lower != "failed:died")
          or any(t in status_lower for t in ("climbed=false", "max_retries", "wall_blocked", "did_not_drop"))
      )
      if post_rr[0] != cur_rr[0] and not is_failed_status: blocked_actions.clear()
      elif action == "press_button" and status.startswith("pressed_button_col_"): blocked_actions.clear()
      elif action == "press_button" and any(t in status_lower for t in ("timeout", "failed")): blocked_actions.setdefault(cur_rr, set()).add(action)
      elif is_noop_step(cur_pos, post_pos, pre_x, int(post_kid.get("x", 0)), status): blocked_actions.setdefault(cur_rr, set()).add(action)
      if post_pos[0] > 0: extra_visited.add(post_pos[0])
      if ping_pong_turns > 0:
        ping_pong_turns -= 1
        if ping_pong_turns == 0:
          room_trace = [room] if room > 0 else []
          ping_pong_room = None
  frames_saved = rec.frames_saved if rec is not None else 0
  p50_ms, p95_ms = percentile(latencies_ms, 50.0), percentile(latencies_ms, 95.0)
  logging.info("Decisions run done: turns=%d p50=%.1fms p95=%.1fms cleared=%s frames=%d", turns_run, p50_ms, p95_ms, cleared, frames_saved)
  return {
      "model": policy.model, "planner_model": planner.model if planner else None,
      "planner_calls": len(planner_lats_ms), "planner_p50_latency_ms": round(percentile(planner_lats_ms, 50.0), 1),
      "start_level": start_level, "have_sword_start": have_sword_start, "have_sword_end": have_sword_end,
      "turns": turns_run, "visited_rooms": sorted(set(world_map.visited_rooms) | extra_visited), "guards_defeated": guards_defeated,
      "deaths": deaths, "cleared": cleared, "p50_latency_ms": round(p50_ms, 1),
      "p95_latency_ms": round(p95_ms, 1), "frames_saved": frames_saved, "sample_decisions": samples,
  }
