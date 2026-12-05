"""Frame-stepped drop-in PiBridgeClient replacement over HeadlessSDLPoPEnv."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import time
from typing import Any

from absl import logging

from headless.headless_env import HeadlessSDLPoPEnv, _PopCharState, _PopState

_HZ = 12.0

_TILE_CHARS: dict[int, str] = {
    0: "_",
    1: ".",
    2: "s",
    3: "P",
    4: "G",
    5: "=",
    6: "b",
    7: "t",
    8: "p",
    9: "_",
    10: "+",
    11: "L",
    12: "t",
    13: "M",
    14: "D",
    15: "B",
    16: "E",
    17: "E",
    18: "c",
    19: "T",
    20: "W",
    21: "X",
    22: "S",
    23: ".",
    24: ".",
    25: "P",
    26: "_",
    27: "_",
    28: "_",
    29: "_",
    30: "T",
}

MACROS: dict[str, list[dict[str, Any]]] = {
    "step_left": [
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.04},
        {"key": "LEFT", "down": True},
        {"sleep": 0.10},
        {"key": "LEFT", "down": False},
        {"sleep": 0.02},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "step_right": [
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.04},
        {"key": "RIGHT", "down": True},
        {"sleep": 0.10},
        {"key": "RIGHT", "down": False},
        {"sleep": 0.02},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "run_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.60},
        {"key": "LEFT", "down": False},
    ],
    "run_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.60},
        {"key": "RIGHT", "down": False},
    ],
    "run_short_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.25},
        {"key": "LEFT", "down": False},
    ],
    "run_short_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.25},
        {"key": "RIGHT", "down": False},
    ],
    "turn_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.08},
        {"key": "LEFT", "down": False},
    ],
    "turn_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.08},
        {"key": "RIGHT", "down": False},
    ],
    "climb_up": [
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
    ],
    "drop_hang": [
        {"key": "DOWN", "down": True},
        {"sleep": 0.15},
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.25},
        {"key": "DOWN", "down": False},
        {"sleep": 0.15},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "stand_jump_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.08},
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
        {"key": "LEFT", "down": False},
    ],
    "stand_jump_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.08},
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
        {"key": "RIGHT", "down": False},
    ],
    "run_jump_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.45},
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
        {"sleep": 0.20},
        {"key": "LEFT", "down": False},
    ],
    "run_jump_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.45},
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
        {"sleep": 0.20},
        {"key": "RIGHT", "down": False},
    ],
    "jump_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.08},
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
        {"key": "LEFT", "down": False},
    ],
    "jump_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.08},
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
        {"key": "RIGHT", "down": False},
    ],
    "pickup": [
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.16},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "strike": [
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.10},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "parry": [
        {"key": "UP", "down": True},
        {"sleep": 0.10},
        {"key": "UP", "down": False},
    ],
    "parry_strike": [
        {"key": "UP", "down": True},
        {"sleep": 0.10},
        {"key": "UP", "down": False},
        {"sleep": 0.12},
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.10},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "advance": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.10},
        {"key": "RIGHT", "down": False},
    ],
    "step_back": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.10},
        {"key": "LEFT", "down": False},
    ],
    "sheathe": [
        {"key": "DOWN", "down": True},
        {"sleep": 0.12},
        {"key": "DOWN", "down": False},
    ],
}


def _sec_to_ticks(sec: float) -> int:
  """Converts a real-time duration in seconds into exact 12 Hz SDLPoP ticks."""
  if sec <= 0.0:
    return 0
  return max(1, round(sec * _HZ))


def _dir_str_from_sbyte(direction: int) -> str:
  if direction == 0:
    return "R"
  if direction == -1:
    return "L"
  return "none"


def _char_dict(c: _PopCharState) -> dict[str, Any]:
  return {
      "room": int(c.room),
      "col": int(c.curr_col),
      "row": int(c.curr_row),
      "x": int(c.x),
      "y": int(c.y),
      "dir": _dir_str_from_sbyte(int(c.direction)),
      "action": int(c.action),
      "alive": int(c.alive) < 0,
      "sword": int(c.sword),
      "charid": int(c.charid),
      "frame": int(c.frame),
      "fall_x": int(c.fall_x),
      "fall_y": int(c.fall_y),
      "curr_seq": int(c.curr_seq),
  }


def _tile_char(fg_byte: int, bg_byte: int) -> str:
  tile_id = fg_byte & 0x1F
  if tile_id == 4:
    return "O" if bg_byte > 0 else "G"
  if tile_id == 10:
    ptype = bg_byte >> 3
    if ptype == 0:
      return "."
    if ptype == 1:
      return "+"
    if ptype == 2:
      return "H"
    if ptype == 3:
      return "F"
    if ptype == 5:
      return "-"
    return "~"
  return _TILE_CHARS.get(tile_id, "W")


def _is_blocking(tile_id: int, bg: int) -> bool:
  return tile_id == 20 or (tile_id == 4 and bg == 0)


def _chomper_safe(
    bg: int, two_away: bool = False, running: bool = False
) -> bool:
  phase = bg & 0x7F
  if running or two_away:
    return 3 <= phase <= 9
  return 3 <= phase <= 4


def _is_at_tile_edge(k: Mapping[str, Any], dir_str: str) -> bool:
  x_in_tile = (k["x"] - 58) % 14
  return (
      dir_str == "R"
      and (
          x_in_tile >= 9
          or (0 <= k["col"] <= 9 and k["x"] >= 58 + (k["col"] + 1) * 14 - 5)
      )
  ) or (dir_str == "L" and x_in_tile <= 5)


class _LevelAdvanced(Exception):
  """Internal signal raised when a skill tick triggers a level clear."""


class HeadlessPiBridge:
  """Drop-in headless replacement for `PiBridgeClient` over `HeadlessSDLPoPEnv`.

  Translates all keyboard events, macros, and closed-loop motor skills into
  exact 12 Hz SDLPoP physics ticks with zero `time.sleep` calls.
  """

  _is_headless_bridge: bool = True

  def __init__(
      self,
      env: HeadlessSDLPoPEnv | None = None,
      start_level: int = 1,
      auto_advance_level: bool = True,
  ) -> None:
    """Initializes the headless bridge and resets to `start_level`.

    Args:
      env: Optional `HeadlessSDLPoPEnv` instance. Created if omitted.
      start_level: Initial level (`1..14`).
      auto_advance_level: If True, automatically resets `env` into `next_level`
        when the player exits a level so `get_state()["level"]` advances like
        live SDLPoP.
    """
    self._env = env if env is not None else HeadlessSDLPoPEnv()
    self._current_level = int(start_level)
    self._auto_advance_level = bool(auto_advance_level)
    self._held: dict[str, bool] = {
        "LEFT": False,
        "RIGHT": False,
        "UP": False,
        "DOWN": False,
        "LEFTSHIFT": False,
    }
    self._total_ticks = 0
    self._quicksave: bytes | None = None
    self._in_skill_level: int | None = None
    self._env.reset(self._current_level)

  @property
  def base_url(self) -> str:
    """Compatibility attribute matching `PiBridgeClient.base_url`."""
    return "headless://sdlpop"

  @property
  def env(self) -> HeadlessSDLPoPEnv:
    """Returns the underlying `HeadlessSDLPoPEnv`."""
    return self._env

  @property
  def total_ticks(self) -> int:
    """Total 12 Hz physics ticks executed through this bridge."""
    return self._total_ticks

  def reset(self, level: int = 1) -> dict[str, Any]:
    """Resets the underlying SDLPoP environment to `level`.

    Args:
      level: Target level (`1..14`).

    Returns:
      Initial state dictionary.
    """
    self._release_all()
    self._current_level = int(level)
    return self._env.reset(self._current_level)

  def close(self) -> None:
    """Releases any held inputs (no-op resource cleanup)."""
    self._release_all()

  def save_snapshot(self) -> bytes:
    """Captures an exact deterministic in-memory snapshot."""
    return self._env.save_snapshot()

  def load_snapshot(self, snap: bytes) -> None:
    """Restores an exact snapshot and updates `_current_level`."""
    self._release_all()
    self._env.load_snapshot(snap)
    self._current_level = int(self._env.get_raw_state().level)

  @contextmanager
  def accelerated_sleep(self) -> Iterator[None]:
    """Temporarily redirects `time.sleep` to `self.advance_seconds`.

    Useful when calling `simple_agent.run_episode()` unmodified so its
    inter-step `time.sleep(...)` waits advance 12 Hz physics instantaneously.
    """
    orig_sleep = time.sleep
    time.sleep = self.advance_seconds  # type: ignore[assignment]
    try:
      yield
    finally:
      time.sleep = orig_sleep  # type: ignore[assignment]

  def health(self) -> dict[str, Any]:
    """Returns health check payload matching `PiBridgeClient.health()`."""
    return {"ok": True, "headless": True}

  def get_state(self) -> dict[str, Any]:
    """Returns read-only state matching `PiBridgeClient.get_state()`."""
    return self._env.get_state()

  def _release_all(self) -> None:
    for k in self._held:
      self._held[k] = False

  def _set_key(self, key: str, down: bool) -> None:
    norm = key.strip().upper()
    if norm.startswith("KEY_"):
      norm = norm[4:]
    if norm == "SHIFT":
      norm = "LEFTSHIFT"
    if norm in self._held:
      self._held[norm] = bool(down)
    elif norm == "F6" and down:
      self._quicksave = self.save_snapshot()
    elif norm == "F9" and down and self._quicksave is not None:
      self.load_snapshot(self._quicksave)

  def _step_ticks(self, ticks: int) -> None:
    for _ in range(ticks):
      rc = self._env.step_raw_fast(
          left=self._held["LEFT"],
          right=self._held["RIGHT"],
          up=self._held["UP"],
          down=self._held["DOWN"],
          shift=self._held["LEFTSHIFT"],
      )
      self._total_ticks += 1
      if rc == 1 and self._auto_advance_level:
        raw = self._env.get_raw_state()
        nxt = int(raw.next_level)
        if 1 <= nxt <= 14:
          self._release_all()
          self._current_level = nxt
          self._env.reset(nxt)
        if (
            self._in_skill_level is not None
            and self._current_level != self._in_skill_level
        ):
          raise _LevelAdvanced()
        break
      if (
          rc == 1
          and self._in_skill_level is not None
          and self._env.level_completed
      ):
        raise _LevelAdvanced()

  def step_ticks(self, ticks: int) -> None:
    """Advances `ticks` physics steps using currently held keys."""
    self._step_ticks(max(0, int(ticks)))

  def advance_seconds(self, sec: float) -> None:
    """Advances `max(1, round(sec * 12))` physics ticks without sleeping."""
    ticks = _sec_to_ticks(float(sec))
    if ticks > 0:
      self._step_ticks(ticks)

  def send_events(self, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Executes keyboard/sleep events in 12 Hz headless physics ticks.

    Sub-tick chord staggers (`sleep <= 0.06` followed by a key-down event) are
    accumulated rather than forcing a full 83 ms tick so two-key chords
    (such as ``UP`` + ``RIGHT``) land on the same physics tick.

    Args:
      events: Sequence of `{"key": ..., "down": ...}` or `{"sleep": sec}`.

    Returns:
      Summary dictionary matching `PiBridgeClient.send_events()`.

    Raises:
      ValueError: If `events` contains an invalid item.
    """
    ev_list = list(events)
    count = len(ev_list)
    accum_s = 0.0
    for idx, ev in enumerate(ev_list):
      if not isinstance(ev, Mapping):
        raise ValueError("each event must be a mapping")
      if "sleep" in ev:
        dur = float(ev["sleep"])
        if dur < 0.0 or dur > 10.0:
          raise ValueError("sleep must be between 0 and 10 seconds")
        accum_s += dur
        next_is_key_down = (
            idx + 1 < count
            and isinstance(ev_list[idx + 1], Mapping)
            and "key" in ev_list[idx + 1]
            and bool(ev_list[idx + 1].get("down", True))
        )
        if next_is_key_down and accum_s <= 0.06:
          continue
        ticks = _sec_to_ticks(accum_s)
        if ticks > 0:
          self._step_ticks(ticks)
          accum_s = 0.0
      elif "key" in ev:
        self._set_key(str(ev["key"]), bool(ev.get("down", True)))
      else:
        raise ValueError("event must contain key or sleep")
    if accum_s > 0.0:
      self._step_ticks(_sec_to_ticks(accum_s))
    return {"ok": True, "events_executed": count}

  def send_macro(self, name: str) -> dict[str, Any]:
    """Executes a named macro on the headless engine.

    Args:
      name: Macro name (e.g. `restart_level`, `step_right`, `pickup`).

    Returns:
      Summary dictionary matching `PiBridgeClient.send_macro()`.

    Raises:
      ValueError: If `name` is unknown.
    """
    norm = name.strip()
    if norm == "restart_level":
      self.reset(self._current_level)
      return {"ok": True, "macro": norm, "events_executed": 1}
    if norm == "quicksave":
      self._quicksave = self.save_snapshot()
      return {"ok": True, "macro": norm, "events_executed": 1}
    if norm == "quickload":
      if self._quicksave is not None:
        self.load_snapshot(self._quicksave)
      return {"ok": True, "macro": norm, "events_executed": 1}
    if norm not in MACROS:
      raise ValueError(f"unknown macro: {name!r}")
    before_rm = int(self._env.get_raw_state().drawn_room)
    res = self.send_events(MACROS[norm])
    after_rm = int(self._env.get_raw_state().drawn_room)
    return {
        "ok": True,
        "macro": norm,
        "events_executed": res["events_executed"],
        "room_changed": after_rm != before_rm,
    }

  def send_skill(self, skill: str, **kwargs: Any) -> dict[str, Any]:
    """Alias matching `PiBridgeClient.send_skill(skill, **kwargs)`."""
    return self.execute_skill(skill, kwargs)

  def execute_skill(
      self, skill: str, params: Mapping[str, Any] | None = None
  ) -> dict[str, Any]:
    """Executes a closed-loop motor skill over headless 12 Hz SDLPoP ticks.

    Args:
      skill: Skill name (`walk_to`, `climb_ledge`, `standing_jump`,
        `running_jump`, `safe_hang_drop`, `fight_guard`, `drink_potion`,
        `pickup`, `enter_exit_door`, `blind_sprint`, `step_to_edge`).
      params: Optional parameter mapping for the skill.

    Returns:
      Result dictionary matching `pi_bridge.py`'s `POST /skill` response.

    Raises:
      ValueError: If `skill` is invalid or required parameters are missing.
    """
    body = dict(params or {})
    name = skill.strip()
    if not name:
      raise ValueError("skill must be a non-empty string")

    t0 = time.monotonic()
    ticks_start = self._total_ticks
    before = self._env.get_state()
    telemetry: dict[str, Any] | None = None
    self._in_skill_level = int(before["level"])

    try:
      if name == "walk_to":
        if "col" not in body:
          raise ValueError("walk_to requires 'col'")
        status, reason = self._skill_walk_to(
            int(body["col"]),
            timeout=float(body.get("timeout", 8.0)),
            fast=bool(body.get("fast", False)),
        )
      elif name == "step_to_edge":
        dir_str = str(body.get("dir", "")).upper()
        if dir_str not in ("L", "R"):
          raise ValueError("step_to_edge requires dir 'L' or 'R'")
        status, reason = self._skill_step_to_edge(
            dir_str, timeout=float(body.get("timeout", 2.5))
        )
      elif name == "climb_ledge":
        dir_str = str(body.get("dir", "")).upper()
        if dir_str not in ("L", "R"):
          raise ValueError("climb_ledge requires dir 'L' or 'R'")
        status, reason, telemetry = self._skill_climb_ledge(
            dir_str, retries=int(body.get("retries", 3))
        )
      elif name == "safe_hang_drop":
        dir_str = str(body.get("dir", "")).upper()
        if dir_str not in ("L", "R"):
          raise ValueError("safe_hang_drop requires dir 'L' or 'R'")
        status, reason = self._skill_safe_hang_drop(
            dir_str, timeout=float(body.get("timeout", 5.0))
        )
      elif name == "running_jump":
        dir_str = str(body.get("dir", "")).upper()
        if dir_str not in ("L", "R"):
          raise ValueError("running_jump requires dir 'L' or 'R'")
        status, reason = self._skill_running_jump(
            dir_str,
            timeout=float(body.get("timeout", 4.0)),
            fast=bool(body.get("fast", False)),
        )
      elif name == "standing_jump":
        dir_str = str(body.get("dir", "")).upper()
        if dir_str not in ("L", "R"):
          raise ValueError("standing_jump requires dir 'L' or 'R'")
        status, reason = self._skill_standing_jump(
            dir_str,
            timeout=float(body.get("timeout", 4.0)),
            fast=bool(body.get("fast", False)),
        )
      elif name == "drink_potion":
        if "col" not in body:
          raise ValueError("drink_potion requires 'col'")
        status, reason = self._skill_drink_potion(
            int(body["col"]), timeout=float(body.get("timeout", 5.0))
        )
      elif name == "fight_guard":
        status, reason, telemetry = self._skill_fight_guard(
            max_sec=float(body.get("max_sec", 25.0))
        )
      elif name == "pickup":
        col = int(body["col"]) if "col" in body else None
        status, reason = self._skill_pickup(
            col=col, timeout=float(body.get("timeout", 3.5))
        )
      elif name == "enter_exit_door":
        col = int(body["col"]) if "col" in body else None
        status, reason = self._skill_enter_exit_door(
            col=col, timeout=float(body.get("timeout", 5.0))
        )
      elif name == "blind_sprint":
        dir_str = str(body.get("dir", "")).upper()
        if dir_str not in ("L", "R"):
          raise ValueError("blind_sprint requires dir 'L' or 'R'")
        status, reason = self._skill_blind_sprint(
            dir_str, max_sec=float(body.get("max_sec", 20.0))
        )
      else:
        raise ValueError(f"unknown skill: {skill!r}")
    except _LevelAdvanced:
      status, reason = "ok", "level_cleared"
    finally:
      self._in_skill_level = None
      self._release_all()

    after = self._env.get_state()
    resp: dict[str, Any] = {
        "ok": True,
        "skill": name,
        "status": status,
        "reason": reason,
        "room_changed": after["drawn_room"] != before["drawn_room"],
        "ticks_elapsed": self._total_ticks - ticks_start,
        "elapsed_s": round(time.monotonic() - t0, 4),
        "before": {
            "room": before["drawn_room"],
            "col": before["kid"]["col"],
            "row": before["kid"]["row"],
            "x": before["kid"]["x"],
            "hitp_curr": before["hitp_curr"],
            "guardhp_curr": before["guardhp_curr"],
        },
        "state": after,
    }
    if telemetry is not None:
      resp["telemetry"] = telemetry
      for k, v in telemetry.items():
        if k != "ok":
          resp[k] = v
    return resp

  # ------------------------------------------------------------------
  # Low-level raw observation & tile helpers (drawn_room + 4 neighbors)
  # ------------------------------------------------------------------

  def _snap(self) -> dict[str, Any]:
    raw = self._env.get_raw_state()
    return {
        "raw": raw,
        "level": int(raw.level),
        "drawn_room": int(raw.drawn_room),
        "have_sword": int(raw.have_sword),
        "hitp_curr": int(raw.hitp_curr),
        "hitp_max": int(raw.hitp_max),
        "guardhp_curr": int(raw.guardhp_curr),
        "is_feather_fall": int(raw.is_feather_fall),
        "kid": _char_dict(raw.kid),
        "guard_full": _char_dict(raw.guard),
        "links": {
            "left": int(raw.room_links[0]),
            "right": int(raw.room_links[1]),
            "up": int(raw.room_links[2]),
            "down": int(raw.room_links[3]),
        },
    }

  def _tile_at(
      self, raw: _PopState, room: int, row: int, col: int
  ) -> tuple[int, int]:
    tid, bg = self._raw_tile_at(raw, room, row, col)
    if tid in (26, 27, 28, 29):
      return 0, bg
    return tid, bg

  def _raw_tile_at(
      self, raw: _PopState, room: int, row: int, col: int
  ) -> tuple[int, int]:
    dr = int(raw.drawn_room)
    if not (1 <= room <= 24) or not (0 <= row < 3):
      return 20, 0
    if room == dr:
      if 0 <= col < 10:
        idx = 10 * row + col
        return int(raw.curr_fg[idx]) & 0x1F, int(raw.curr_bg[idx])
      if col == -1:
        if 1 <= raw.room_links[0] <= 24:
          return int(raw.left_edge_fg[row]) & 0x1F, int(raw.left_edge_bg[row])
        return 20, 0
      if col == 10:
        if 1 <= raw.room_links[1] <= 24:
          return int(raw.right_edge_fg[row]) & 0x1F, int(
              raw.right_edge_bg[row]
          )
        return 20, 0
      if col < -1:
        return (1, 0) if 1 <= raw.room_links[0] <= 24 else (20, 0)
      return (1, 0) if 1 <= raw.room_links[1] <= 24 else (20, 0)
    if room == int(raw.room_links[2]) and row == 2 and 0 <= col < 10:
      return int(raw.above_bottom_fg[col]) & 0x1F, int(raw.above_bottom_bg[col])
    if room == int(raw.room_links[3]) and row == 0 and 0 <= col < 10:
      return int(raw.below_top_fg[col]) & 0x1F, int(raw.below_top_bg[col])
    if room == int(raw.room_links[0]) and col == 9 and 0 <= row < 3:
      return int(raw.left_edge_fg[row]) & 0x1F, int(raw.left_edge_bg[row])
    if room == int(raw.room_links[1]) and col == 0 and 0 <= row < 3:
      return int(raw.right_edge_fg[row]) & 0x1F, int(raw.right_edge_bg[row])
    return 1, 0

  def _is_walk_hazard(
      self, raw: _PopState, room: int, row: int, col: int, tile_id: int
  ) -> bool:
    if tile_id in (0, 2, 9):
      return True
    if tile_id == 11 and row < 2:
      below_tid, _ = self._tile_at(raw, room, row + 1, col)
      return below_tid in (0, 2, 9)
    return False

  def _is_safe_loose_drop_target(
      self,
      raw: _PopState,
      room: int,
      row: int,
      col: int,
      target_col: int,
      tile_id: int,
  ) -> bool:
    if col != target_col or tile_id != 11 or row != 0:
      return False
    b1_tid, _ = self._tile_at(raw, room, 1, col)
    b2_tid, b2_bg = self._tile_at(raw, room, 2, col)
    return (
        b1_tid in (0, 9)
        and b2_tid not in (0, 2, 9)
        and not _is_blocking(b2_tid, b2_bg)
    )

  def _is_safe_border_drop(
      self, raw: _PopState, room: int, row: int, col: int, tile_id: int
  ) -> bool:
    if col not in (-1, 10) or tile_id not in (0, 9) or row >= 2:
      return False
    btid, bbg = self._tile_at(raw, room, row + 1, col)
    return btid not in (0, 2, 6, 9, 11) and not _is_blocking(btid, bbg)

  def _has_undrunk_potion_near(
      self, raw: _PopState, room: int, row: int, col: int
  ) -> bool:
    for dc in (-1, 0, 1):
      tid, bg = self._tile_at(raw, room, row, col + dc)
      if tid == 10 and (bg >> 3) > 0:
        return True
    return False

  # ------------------------------------------------------------------
  # Motor primitives in exact 12 Hz ticks
  # ------------------------------------------------------------------

  def _turn_to(self, dir_str: str) -> dict[str, Any]:
    snap = self._snap()
    if snap["kid"]["dir"] == dir_str and snap["kid"]["action"] == 0:
      return snap
    key = "RIGHT" if dir_str == "R" else "LEFT"
    for _ in range(2):
      snap = self._snap()
      if snap["kid"]["dir"] == dir_str and snap["kid"]["action"] == 0:
        return snap
      already_dir = snap["kid"]["dir"] == dir_str
      if not already_dir:
        k_turn = snap["kid"]
        cur_d = k_turn["dir"]
        opp_c = k_turn["col"] + (1 if cur_d == "R" else -1)
        xin_t = (k_turn["x"] - 58) % 14
        edge_pit = (
            cur_d in ("R", "L")
            and k_turn["action"] == 0
            and (
                (cur_d == "R" and xin_t >= 8)
                or (cur_d == "L" and xin_t <= 6)
            )
            and self._tile_at(snap["raw"], k_turn["room"], k_turn["row"], opp_c)[0]
            in (0, 2, 9, 11)
        )
        if edge_pit:
          self._set_key("LEFTSHIFT", True)
          self._step_ticks(1)
        self._set_key(key, True)
        self._step_ticks(1)
        self._set_key(key, False)
        if edge_pit:
          self._set_key("LEFTSHIFT", False)
      max_ticks = _sec_to_ticks(0.65 if already_dir else 0.85)
      for _ in range(max_ticks):
        self._step_ticks(1)
        snap = self._snap()
        if snap["kid"]["dir"] == dir_str and snap["kid"]["action"] == 0:
          return snap
    return snap

  def _sheathe_if_drawn(self) -> dict[str, Any]:
    snap = self._snap()
    if snap["kid"]["sword"] == 2:
      self._set_key("DOWN", True)
      self._step_ticks(1)
      self._set_key("DOWN", False)
      for _ in range(_sec_to_ticks(0.75)):
        self._step_ticks(1)
        snap = self._snap()
        if snap["kid"]["sword"] == 0 and snap["kid"]["action"] == 0:
          break
    return snap

  def _tap_step_no_shift(self, dir_str: str, hold_s: float = 0.08) -> None:
    key = "RIGHT" if dir_str == "R" else "LEFT"
    self._set_key(key, True)
    self._step_ticks(_sec_to_ticks(hold_s))
    self._set_key(key, False)

  def _careful_step(
      self,
      dir_str: str,
      hold_s: float = 0.10,
      shift_tail_s: float = 0.30,
      pre_sleep_s: float = 0.08,
  ) -> None:
    key = "RIGHT" if dir_str == "R" else "LEFT"
    self._set_key("LEFTSHIFT", True)
    self._step_ticks(_sec_to_ticks(pre_sleep_s))
    self._set_key(key, True)
    self._step_ticks(_sec_to_ticks(hold_s))
    self._set_key(key, False)
    self._step_ticks(_sec_to_ticks(shift_tail_s))
    self._set_key("LEFTSHIFT", False)

  def _wait_settled(self, max_s: float = 0.45) -> dict[str, Any]:
    snap = self._snap()
    for _ in range(_sec_to_ticks(max_s)):
      if snap["kid"]["action"] == 0 and snap["kid"]["fall_y"] == 0:
        break
      self._step_ticks(1)
      snap = self._snap()
    return snap

  def _wait_true_idle(self, max_s: float = 0.65) -> dict[str, Any]:
    snap = self._snap()
    idle_streak = 0
    last_seq = snap["kid"]["curr_seq"]
    for _ in range(_sec_to_ticks(max_s)):
      k = snap["kid"]
      if k["action"] == 0 and k["fall_y"] == 0:
        if k["curr_seq"] == 6563:
          return snap
        if k["curr_seq"] == last_seq:
          idle_streak += 1
          if idle_streak >= 2:
            return snap
        else:
          idle_streak = 0
          last_seq = k["curr_seq"]
      else:
        idle_streak = 0
        last_seq = k["curr_seq"]
      self._step_ticks(1)
      snap = self._snap()
    return snap

  def _wait_opening_gate(
      self, room: int, row: int, col: int, timeout_s: float = 1.6
  ) -> tuple[bool, int]:
    """Waits if a gate at `(room, row, col)` is actively opening.

    Args:
      room: Room ID containing the gate tile.
      row: Row index (`0..2`) of the gate tile.
      col: Column index (`0..9`) of the gate tile.
      timeout_s: Maximum wall-seconds in game ticks to wait once opening.

    Returns:
      Tuple `(opened, ticks_waited)` where `opened` is True if the tile is no
      longer blocking (`tid != 4` or `bg >= 112`).
    """
    snap0 = self._snap()
    t0, b0 = self._tile_at(snap0["raw"], room, row, col)
    if t0 != 4 or b0 >= 112:
      return True, 0
    ticks = 0
    for _ in range(3):
      self._step_ticks(1)
      ticks += 1
      s = self._snap()
      if not s["kid"]["alive"]:
        return False, ticks
      t1, b1 = self._tile_at(s["raw"], room, row, col)
      if t1 != 4 or b1 >= 112:
        return True, ticks
      if b1 > b0:
        break
    else:
      return False, ticks
    prev_b = b1
    for _ in range(_sec_to_ticks(timeout_s)):
      self._step_ticks(1)
      ticks += 1
      s = self._snap()
      if not s["kid"]["alive"]:
        return False, ticks
      tn, bn = self._tile_at(s["raw"], room, row, col)
      if tn != 4 or bn >= 112:
        return True, ticks
      if bn <= prev_b:
        return False, ticks
      prev_b = bn
    return False, ticks

  def _wait_chomper_safe(
      self, room: int, row: int, col: int, timeout_s: float = 2.5
  ) -> tuple[dict[str, Any], int]:
    first_phase = None
    stable_ticks = 0
    ticks_used = 0
    for _ in range(_sec_to_ticks(timeout_s)):
      snap = self._snap()
      if not snap["kid"]["alive"]:
        return snap, ticks_used
      tid, bg = self._tile_at(snap["raw"], room, row, col)
      if tid != 18:
        return snap, ticks_used
      phase = bg & 0x7F
      if 3 <= phase <= 4:
        return snap, ticks_used
      if phase != first_phase:
        first_phase = phase
        stable_ticks = 0
      else:
        stable_ticks += 1
        if stable_ticks >= 7 and 3 <= phase <= 7:
          return snap, ticks_used
      self._step_ticks(1)
      ticks_used += 1
    return self._snap(), ticks_used

  def _cross_chomper_tile(
      self,
      start_room: int,
      start_row: int,
      ch_col: int,
      step_dir: str,
      on_tile: bool = False,
  ) -> tuple[str, str, int]:
    step_delta = 1 if step_dir == "R" else -1
    dir_key = "RIGHT" if step_dir == "R" else "LEFT"
    self._turn_to(step_dir)
    waited_ticks = 0
    if not on_tile:
      kc0 = self._snap()["kid"]
      if kc0["col"] == ch_col - step_delta:
        x_t0 = (kc0["x"] - 58) % 14
        if (step_dir == "L" and x_t0 >= 9) or (step_dir == "R" and x_t0 <= 4):
          self._careful_step(step_dir, hold_s=0.05, shift_tail_s=0.22)
          self._wait_true_idle(0.75)
      snap_c, waited_ticks = self._wait_chomper_safe(
          start_room, start_row, ch_col
      )
      if not snap_c["kid"]["alive"]:
        return "stopped", "died", waited_ticks
    else:
      snap_c = self._snap()
    clear_c1 = ch_col + step_delta
    clear_c2 = ch_col + 2 * step_delta
    clear_c3 = ch_col + 3 * step_delta
    t2, b2 = self._tile_at(snap_c["raw"], start_room, start_row, clear_c2)
    t1, b1 = self._tile_at(snap_c["raw"], start_room, start_row, clear_c1)
    t3, _ = self._tile_at(snap_c["raw"], start_room, start_row, clear_c3)
    guard_info = snap_c.get("guard_full", {})
    guard_ahead = (
        bool(guard_info.get("alive"))
        and guard_info.get("room") == start_room
        and guard_info.get("row") == start_row
        and (
            (step_dir == "R" and int(guard_info.get("col", -1)) >= ch_col)
            or (step_dir == "L" and int(guard_info.get("col", 99)) <= ch_col)
        )
    )
    # Stop at clear_c1 when a live guard is ahead on this row so the Kid does
    # not sprint unarmed past the chomper into melee range.
    can_c2 = (
        0 <= clear_c2 < 10
        and not guard_ahead
        and not self._is_walk_hazard(snap_c["raw"], start_room, start_row, clear_c2, t2)
        and not (
            0 <= clear_c3 < 10
            and self._is_walk_hazard(
                snap_c["raw"], start_room, start_row, clear_c3, t3
            )
        )
        and not _is_blocking(t2, b2)
        and t2 != 18
    )
    can_c1 = not self._is_walk_hazard(
        snap_c["raw"], start_room, start_row, clear_c1, t1
    ) and not _is_blocking(t1, b1)
    c1_entry_x = None
    self._set_key(dir_key, True)
    try:
      for _ in range(_sec_to_ticks(1.65)):
        self._step_ticks(1)
        kc = self._snap()["kid"]
        if not kc["alive"]:
          return "stopped", "died", waited_ticks
        if kc["room"] != start_room:
          return "reached", "room_changed", waited_ticks
        if kc["row"] != start_row:
          return "stopped", "row_changed", waited_ticks
        if not can_c2 and can_c1:
          if 0 <= clear_c2 < 10:
            near_clear = (
                step_dir == "R"
                and kc["col"] >= ch_col
                and kc["x"] >= 58 + ch_col * 14 + 9
            ) or (
                step_dir == "L"
                and kc["col"] <= ch_col
                and kc["x"] <= 58 + ch_col * 14 + 4
            )
          else:
            near_clear = (
                step_dir == "R"
                and kc["col"] >= clear_c1
                and kc["x"] >= 58 + clear_c1 * 14 + 3
            ) or (
                step_dir == "L"
                and kc["col"] <= clear_c1
                and kc["x"] <= 58 + clear_c1 * 14 + 10
            )
          if near_clear:
            break
        past_c1 = (step_dir == "R" and kc["col"] >= clear_c1) or (
            step_dir == "L" and kc["col"] <= clear_c1
        )
        if past_c1:
          if c1_entry_x is None:
            c1_entry_x = kc["x"]
          if can_c2 and (
              (step_dir == "R" and kc["col"] >= clear_c2)
              or (step_dir == "L" and kc["col"] <= clear_c2)
          ):
            break
          if not can_c2 and can_c1:
            break
          if not can_c1 and kc["col"] != ch_col:
            break
    finally:
      self._set_key(dir_key, False)
    if not can_c2 and can_c1:
      self._set_key("LEFTSHIFT", True)
      self._step_ticks(3)
      self._set_key("LEFTSHIFT", False)
    self._wait_true_idle(0.75)
    kc_end = self._snap()["kid"]
    if not kc_end["alive"]:
      return "stopped", "died", waited_ticks
    if kc_end["room"] != start_room:
      return "reached", "room_changed", waited_ticks
    if kc_end["row"] != start_row:
      return "stopped", "row_changed", waited_ticks
    return "ok", "crossed", waited_ticks

  def _run_safe_corridor(
      self,
      start_room: int,
      start_row: int,
      dir_str: str,
      safe_target: int,
      run_stop_dist: int,
      timeout_s: float,
  ) -> tuple[str, str]:
    delta = 1 if dir_str == "R" else -1
    dir_key = "RIGHT" if dir_str == "R" else "LEFT"
    snap = self._turn_to(dir_str)
    last_x = snap["kid"]["x"]
    stall_ticks = 0
    self._set_key(dir_key, True)
    try:
      for _ in range(_sec_to_ticks(timeout_s)):
        self._step_ticks(1)
        snap = self._snap()
        k = snap["kid"]
        if not k["alive"]:
          return "stopped", "died"
        if k["room"] != start_room:
          return "reached", "room_changed"
        if k["row"] != start_row:
          return "stopped", "row_changed"
        cur_rt, _ = self._tile_at(snap["raw"], start_room, start_row, k["col"])
        if cur_rt == 18:
          continue
        if abs(safe_target - k["col"]) <= run_stop_dist:
          break
        nt, nb = self._tile_at(
            snap["raw"], start_room, start_row, k["col"] + delta
        )
        ch2 = k["col"] + 2 * delta
        ch3 = k["col"] + 3 * delta
        if (
            self._is_walk_hazard(
                snap["raw"], start_room, start_row, k["col"] + delta, nt
            )
            or _is_blocking(nt, nb)
            or nt == 18
            or (
                0 <= ch2 < 10
                and self._tile_at(snap["raw"], start_room, start_row, ch2)[0]
                == 18
            )
            or (
                0 <= ch3 < 10
                and self._tile_at(snap["raw"], start_room, start_row, ch3)[0]
                == 18
            )
        ):
          break
        if k["x"] != last_x:
          last_x = k["x"]
          stall_ticks = 0
        else:
          stall_ticks += 1
          if stall_ticks > _sec_to_ticks(0.70):
            break
    finally:
      self._set_key(dir_key, False)
    self._wait_true_idle(0.50)
    return "ok", "stopped"

  def _skill_walk_to(
      self, target_col: int, timeout: float = 8.0, fast: bool = False
  ) -> tuple[str, str]:
    if not (-1 <= target_col <= 10):
      raise ValueError("col must be between -1 and 10")
    snap = self._snap()
    kid = snap["kid"]
    start_room = kid["room"]
    start_row = kid["row"]
    if target_col in (-1, 10):
      snap = self._sheathe_if_drawn()
      kid = snap["kid"]
      start_room = kid["room"]
      start_row = kid["row"]
      dir_str = "L" if target_col == -1 else "R"
      delta = -1 if target_col == -1 else 1
      dir_key = "LEFT" if dir_str == "L" else "RIGHT"

      safe_target = target_col
      pit_clamped = False
      border_hazard = False
      for c in range(kid["col"] + delta, target_col + 3 * delta, delta):
        tid, bg = self._tile_at(snap["raw"], start_room, start_row, c)
        if self._is_walk_hazard(
            snap["raw"], start_room, start_row, c, tid
        ) and not self._is_safe_border_drop(
            snap["raw"], start_room, start_row, c, tid
        ):
          in_cur_or_edge = (delta == -1 and c >= -1) or (
              delta == 1 and c <= 10
          )
          if in_cur_or_edge:
            safe_target = c - delta
            pit_clamped = True
          else:
            border_hazard = True
          break
        if _is_blocking(tid, bg):
          break
      if pit_clamped and kid["col"] == safe_target:
        return "stopped", "pit_edge"
      if pit_clamped or not fast or border_hazard:
        run_stop_dist = 3 if (pit_clamped or border_hazard) else 2
        near_chomper = any(
            0 <= kid["col"] + sd * delta < 10
            and self._tile_at(
                snap["raw"], start_room, start_row, kid["col"] + sd * delta
            )[0]
            == 18
            for sd in (0, 1, 2, 3)
        )
        if abs(safe_target - kid["col"]) > run_stop_dist and not near_chomper:
          rst, rrs = self._run_safe_corridor(
              start_room,
              start_row,
              dir_str,
              safe_target,
              run_stop_dist,
              min(float(timeout), 4.0),
          )
          if rst != "ok":
            return rst, rrs
        max_step_ticks = _sec_to_ticks(max(float(timeout), 20.0))
        t_start = self._total_ticks
        stuck_steps = 0
        best_prog_col = kid["col"]
        best_prog_x = kid["x"]
        blocked_streak = 0
        checked_gates: set[int] = set()
        while self._total_ticks - t_start < max_step_ticks and stuck_steps < 20:
          snap = self._snap()
          k = snap["kid"]
          if not k["alive"]:
            return "stopped", "died"
          if k["room"] != start_room:
            return "reached", "room_changed"
          if k["row"] != start_row:
            return "stopped", "row_changed"
          if pit_clamped and k["col"] == safe_target:
            return "stopped", "pit_edge"
          step_dir = "R" if safe_target > k["col"] else "L"
          step_delta = 1 if step_dir == "R" else -1
          cur_t, cur_b = self._tile_at(
              snap["raw"], start_room, start_row, k["col"]
          )
          if cur_t == 18:
            cst, crs, cw = self._cross_chomper_tile(
                start_room, start_row, k["col"], step_dir, on_tile=True
            )
            t_start += cw
            if cst != "ok":
              return cst, crs
            continue
          nt, nb = self._tile_at(
              snap["raw"], start_room, start_row, k["col"] + step_delta
          )
          at_tile_edge = _is_at_tile_edge(k, step_dir)
          in_room_next = (
              step_delta == -1 and k["col"] + step_delta >= -1
          ) or (step_delta == 1 and k["col"] + step_delta <= 10)
          if (
              in_room_next
              and self._is_walk_hazard(
                  snap["raw"], start_room, start_row, k["col"] + step_delta, nt
              )
              and not self._is_safe_border_drop(
                  snap["raw"], start_room, start_row, k["col"] + step_delta, nt
              )
              and at_tile_edge
          ):
            return "stopped", "pit_edge"
          gate_col = k["col"] + step_delta
          if nt == 4 and nb < 112 and gate_col not in checked_gates:
            checked_gates.add(gate_col)
            opened, gw = self._wait_opening_gate(start_room, start_row, gate_col)
            if opened:
              t_start += gw
            snap = self._snap()
            k = snap["kid"]
            if not k["alive"]:
              return "stopped", "died"
            if k["room"] != start_room:
              return "reached", "room_changed"
            if k["row"] != start_row:
              return "stopped", "row_changed"
            cur_t, cur_b = self._tile_at(
                snap["raw"], start_room, start_row, k["col"]
            )
            nt, nb = self._tile_at(
                snap["raw"], start_room, start_row, k["col"] + step_delta
            )
          next_blocked = (
              _is_blocking(nt, nb)
              or (nt == 4 and nb < 112)
              or (step_delta == 1 and cur_t == 4 and cur_b < 112)
              or (step_delta == -1 and nt in (7, 12))
              or (step_delta == 1 and cur_t in (7, 12))
          )
          if next_blocked and at_tile_edge:
            return "stopped", "wall_blocked"
          if nt == 18:
            cst, crs, cw = self._cross_chomper_tile(
                start_room,
                start_row,
                k["col"] + step_delta,
                step_dir,
                on_tile=False,
            )
            t_start += cw
            if cst != "ok":
              return cst, crs
            ks_post = self._snap()
            kp = ks_post["kid"]
            if abs(safe_target - kp["col"]) > run_stop_dist + 1 and not any(
                0 <= kp["col"] + sd * step_delta < 10
                and (
                    self._tile_at(
                        ks_post["raw"],
                        start_room,
                        start_row,
                        kp["col"] + sd * step_delta,
                    )[0]
                    == 18
                    or self._is_walk_hazard(
                        ks_post["raw"],
                        start_room,
                        start_row,
                        kp["col"] + sd * step_delta,
                        self._tile_at(
                            ks_post["raw"],
                            start_room,
                            start_row,
                            kp["col"] + sd * step_delta,
                        )[0],
                    )
                )
                for sd in (1, 2, 3)
            ):
              rst, rrs = self._run_safe_corridor(
                  start_room,
                  start_row,
                  step_dir,
                  safe_target,
                  run_stop_dist,
                  3.0,
              )
              if rst != "ok":
                return rst, rrs
            continue
          if (
              not next_blocked
              and abs(safe_target - k["col"]) >= run_stop_dist + 2
              and not any(
                  0 <= k["col"] + sd * step_delta < 10
                  and (
                      self._tile_at(
                          snap["raw"],
                          start_room,
                          start_row,
                          k["col"] + sd * step_delta,
                      )[0]
                      == 18
                      or _is_blocking(
                          *self._tile_at(
                              snap["raw"],
                              start_room,
                              start_row,
                              k["col"] + sd * step_delta,
                          )
                      )
                      or self._is_walk_hazard(
                          snap["raw"],
                          start_room,
                          start_row,
                          k["col"] + sd * step_delta,
                          self._tile_at(
                              snap["raw"],
                              start_room,
                              start_row,
                              k["col"] + sd * step_delta,
                          )[0],
                      )
                  )
                  for sd in (1, 2, 3)
              )
          ):
            rst, rrs = self._run_safe_corridor(
                start_room,
                start_row,
                step_dir,
                safe_target,
                run_stop_dist,
                3.0,
            )
            if rst != "ok":
              return rst, rrs
            continue
          self._turn_to(step_dir)
          snap_p = self._snap()
          prev_x = snap_p["kid"]["x"]
          at_border_flip = k["col"] in (-1, 0, 9, 10)
          if self._has_undrunk_potion_near(
              snap_p["raw"], start_room, start_row, snap_p["kid"]["col"]
          ):
            self._tap_step_no_shift(step_dir, hold_s=0.08)
          elif at_border_flip and (border_hazard or not fast):
            self._careful_step(
                step_dir,
                hold_s=0.08,
                shift_tail_s=0.40,
                pre_sleep_s=0.08,
            )
          else:
            self._careful_step(step_dir, shift_tail_s=0.40)
          if (
              0 <= k["col"] + 2 * step_delta < 10
              and self._tile_at(
                  snap["raw"], start_room, start_row, k["col"] + 2 * step_delta
              )[0]
              == 18
          ):
            self._wait_true_idle(0.55)
          elif self._snap()["kid"]["action"] != 0:
            self._wait_settled(0.45)
          after_k = self._snap()["kid"]
          if after_k["room"] != start_room:
            return "reached", "room_changed"
          if after_k["action"] == 5 and next_blocked:
            return "stopped", "wall_blocked"
          if after_k["col"] != best_prog_col and (
              (step_delta == 1 and after_k["col"] > best_prog_col)
              or (step_delta == -1 and after_k["col"] < best_prog_col)
          ):
            best_prog_col = after_k["col"]
            best_prog_x = after_k["x"]
            blocked_streak = 0
          elif (after_k["x"] - best_prog_x) * step_delta >= 3:
            best_prog_x = after_k["x"]
            blocked_streak = 0
          else:
            blocked_streak += 1
            if next_blocked and blocked_streak >= 2:
              self._wait_true_idle(0.35)
              return "stopped", "wall_blocked"
          if after_k["x"] == prev_x or after_k["action"] == 5:
            if after_k["action"] == 5:
              self._wait_true_idle(0.35)
            stuck_steps += 1
            if stuck_steps >= 2:
              if in_room_next and self._is_walk_hazard(
                  snap["raw"], start_room, start_row, k["col"] + step_delta, nt
              ):
                return "stopped", "pit_edge"
              return "stopped", "wall_blocked"
          else:
            stuck_steps = 0
        return "timeout", "timeout"

      if kid["action"] != 0 and not (
          fast and kid["dir"] == dir_str and kid["action"] == 1
      ):
        snap = self._wait_true_idle(0.12 if fast else 0.55)
        kid = snap["kid"]
        if not kid["alive"]:
          return "stopped", "died"
        if kid["room"] != start_room:
          return "reached", "room_changed"
        if kid["row"] != start_row:
          return "stopped", "row_changed"
      cross_ticks = _sec_to_ticks(min(float(timeout) + 2.0, 8.0))
      for chk_col in (kid["col"], kid["col"] + delta):
        if 0 <= chk_col < 10:
          cht, chbg = self._tile_at(snap["raw"], start_room, start_row, chk_col)
          if cht == 18 and not _chomper_safe(chbg):
            snap, _ = self._wait_chomper_safe(start_room, start_row, chk_col)
            kid = snap["kid"]
            if not kid["alive"]:
              return "stopped", "died"
      t_start = self._total_ticks
      last_x = kid["x"]
      last_move_tick = t_start
      pit_hit = False
      self._set_key(dir_key, True)
      try:
        hard_deadline = self._total_ticks + cross_ticks * 3
        while self._total_ticks - t_start < cross_ticks and self._total_ticks < hard_deadline:
          self._step_ticks(1)
          snap = self._snap()
          k = snap["kid"]
          if not k["alive"]:
            return "stopped", "died"
          if k["room"] != start_room:
            return "reached", "room_changed"
          if k["row"] != start_row:
            return "stopped", "row_changed"
          nt, nb = self._tile_at(
              snap["raw"], start_room, start_row, k["col"] + delta
          )
          if nt == 4 and 0 < nb < 112 and 0 <= k["col"] + delta < 10:
            self._set_key(dir_key, False)
            opened, gw = self._wait_opening_gate(
                start_room, start_row, k["col"] + delta
            )
            t_start += gw
            snap = self._snap()
            k = snap["kid"]
            if not k["alive"]:
              return "stopped", "died"
            if k["room"] != start_room:
              return "reached", "room_changed"
            if k["row"] != start_row:
              return "stopped", "row_changed"
            last_x = k["x"]
            last_move_tick = self._total_ticks
            self._set_key(dir_key, True)
            if opened:
              continue
          if self._is_walk_hazard(
              snap["raw"], start_room, start_row, k["col"] + delta, nt
          ) and not self._is_safe_border_drop(
              snap["raw"], start_room, start_row, k["col"] + delta, nt
          ):
            pit_hit = True
            break
          ch_next = k["col"] + delta
          ch_two = k["col"] + 2 * delta
          ch_three = k["col"] + 3 * delta
          if (
              0 <= ch_next < 10
              and self._tile_at(snap["raw"], start_room, start_row, ch_next)[0]
              == 18
          ):
            _, ch_bg = self._tile_at(
                snap["raw"], start_room, start_row, ch_next
            )
            has_second_chomper = (
                0 <= ch_three < 10
                and self._tile_at(snap["raw"], start_room, start_row, ch_three)[0]
                == 18
            )
            if has_second_chomper or not _chomper_safe(ch_bg):
              self._set_key(dir_key, False)
              if k["action"] == 1:
                self._set_key("LEFTSHIFT", True)
                self._step_ticks(3)
                self._set_key("LEFTSHIFT", False)
              self._wait_true_idle(0.35)
              cst, crs, cw = self._cross_chomper_tile(
                  start_room, start_row, ch_next, dir_str, on_tile=False
              )
              t_start += cw
              if cst != "ok":
                return cst, crs
              last_x = self._snap()["kid"]["x"]
              last_move_tick = self._total_ticks
              self._set_key(dir_key, True)
              continue
          elif (
              0 <= ch_two < 10
              and self._tile_at(snap["raw"], start_room, start_row, ch_two)[0]
              == 18
          ):
            _, ch_bg = self._tile_at(snap["raw"], start_room, start_row, ch_two)
            if not _chomper_safe(ch_bg, two_away=True):
              self._set_key(dir_key, False)
              if k["action"] == 1:
                self._set_key("LEFTSHIFT", True)
                self._step_ticks(3)
                self._set_key("LEFTSHIFT", False)
              self._wait_true_idle(0.35)
              snap_c = self._snap()
              if not snap_c["kid"]["alive"]:
                return "stopped", "died"
              if snap_c["kid"]["col"] not in (ch_two, ch_two - delta):
                self._turn_to(dir_str)
                self._careful_step(dir_str, hold_s=0.10)
                self._wait_true_idle(0.35)
              cst, crs, cw = self._cross_chomper_tile(
                  start_room, start_row, ch_two, dir_str, on_tile=False
              )
              t_start += cw
              if cst != "ok":
                return cst, crs
              last_x = self._snap()["kid"]["x"]
              last_move_tick = self._total_ticks
              self._set_key(dir_key, True)
              continue
          if abs(k["x"] - last_x) > 0:
            last_x = k["x"]
            last_move_tick = self._total_ticks
          elif (self._total_ticks - t_start) >= _sec_to_ticks(0.7) and (
              self._total_ticks - max(last_move_tick, t_start + _sec_to_ticks(0.7))
          ) >= _sec_to_ticks(0.6):
            return "stopped", "wall_blocked"
      finally:
        self._set_key(dir_key, False)
      if pit_hit:
        self._wait_true_idle(0.35)
        return "stopped", "pit_edge"
      return "timeout", "timeout"

    on_loose = (
        0 <= kid["col"] < 10
        and self._tile_at(snap["raw"], start_room, start_row, kid["col"])[0]
        == 11
    )
    if kid["action"] != 0 and not on_loose:
      px_col = min(9, max(0, (kid["x"] - 58) // 14))
      lo_c, hi_c = max(0, min(px_col, target_col) - 1), min(9, max(px_col, target_col) + 1)
      chomper_near = any(
          self._tile_at(snap["raw"], start_room, start_row, c)[0] == 18
          for c in range(lo_c, hi_c + 1)
      )
      wait_s = 0.85 if (not fast or chomper_near or kid["col"] in (-1, 9, 10)) else 0.20
      snap = self._wait_true_idle(wait_s)
      kid = snap["kid"]
      if not kid["alive"]:
        return "stopped", "died"
      if kid["room"] != start_room:
        return "stopped", "room_changed"
      if kid["row"] != start_row:
        return "stopped", "row_changed"
    if kid["col"] == target_col:
      return "reached", "already_at_col"

    max_ticks = _sec_to_ticks(max(float(timeout), 14.0))
    t_start = self._total_ticks
    dir_str = "R" if target_col > kid["col"] else "L"
    delta = 1 if dir_str == "R" else -1
    dir_key = "RIGHT" if dir_str == "R" else "LEFT"

    safe_target = target_col
    pit_clamped = False
    pit_col = None
    for c in range(kid["col"] + delta, target_col + delta, delta):
      tid, _ = self._tile_at(snap["raw"], start_room, start_row, c)
      if self._is_walk_hazard(
          snap["raw"], start_room, start_row, c, tid
      ) and not self._is_safe_loose_drop_target(
          snap["raw"], start_room, start_row, c, target_col, tid
      ):
        safe_target = c - delta
        pit_clamped = True
        pit_col = c
        break
    if kid["col"] == safe_target:
      return (
          ("stopped", "pit_edge")
          if pit_clamped
          else ("reached", "already_at_col")
      )

    if on_loose and not self._is_walk_hazard(
        snap["raw"],
        start_room,
        start_row,
        kid["col"] + delta,
        self._tile_at(snap["raw"], start_room, start_row, kid["col"] + delta)[0],
    ):
      self._set_key(dir_key, True)
      try:
        for _ in range(_sec_to_ticks(min(1.5, timeout))):
          self._step_ticks(1)
          lk = self._snap()["kid"]
          if not lk["alive"]:
            return "stopped", "died"
          if lk["room"] != start_room:
            return "stopped", "room_changed"
          if lk["row"] != start_row:
            return "stopped", "row_changed"
          if lk["col"] == safe_target:
            break
      finally:
        self._set_key(dir_key, False)
      self._wait_true_idle(0.25)
      after_k = self._snap()["kid"]
      if not after_k["alive"]:
        return "stopped", "died"
      if after_k["room"] != start_room:
        return "stopped", "room_changed"
      if after_k["row"] != start_row:
        return "stopped", "row_changed"
      if after_k["col"] == safe_target:
        return ("stopped", "pit_edge") if pit_clamped else ("reached", "reached")

    if pit_col is None:
      scan_min = (
          -5 if (fast and safe_target == -1) else (-3 if safe_target == -1 else -1)
      )
      scan_max = (
          14 if (fast and safe_target == 10) else (12 if safe_target == 10 else 10)
      )
      scan_end = max(
          scan_min,
          min(
              scan_max,
              safe_target
              + (5 * delta if (fast and safe_target in (-1, 10)) else 3 * delta),
          ),
      )
      for c in range(kid["col"] + delta, scan_end + delta, delta):
        tid, bg = self._tile_at(snap["raw"], start_room, start_row, c)
        if self._is_walk_hazard(snap["raw"], start_room, start_row, c, tid) or (
            tid == 6 and (c - safe_target) * delta > 0
        ):
          pit_col = c
          break
        if _is_blocking(tid, bg):
          break

    dist = abs(safe_target - kid["col"])
    pit_guard_dist = 2 if (fast and pit_col in (-1, 10)) else 3
    pit_too_close = pit_col is not None and abs(pit_col - kid["col"]) <= pit_guard_dist
    border_run_through = (
        fast
        and safe_target in (-1, 10)
        and pit_col is None
        and snap["links"].get("left" if safe_target == -1 else "right", 0) > 0
    )
    stop_dist = (
        0
        if border_run_through
        else (
            3
            if (safe_target in (-1, 10) and pit_col is not None)
            else (
                1
                if (
                    fast
                    and not pit_clamped
                    and (
                        pit_col is None
                        or abs(pit_col - safe_target) >= 3
                        or pit_col in (-1, 10)
                    )
                )
                else 2
            )
        )
    )
    ahead_clear = True
    for step_ahead in (1, 2, 3):
      ac = kid["col"] + step_ahead * delta
      if not (0 <= ac < 10):
        break
      at, ab = self._tile_at(snap["raw"], start_room, start_row, ac)
      if (
          self._is_walk_hazard(snap["raw"], start_room, start_row, ac, at)
          or at == 18
          or (step_ahead == 1 and _is_blocking(at, ab))
      ):
        ahead_clear = False
        break

    if dist >= (2 if fast else 3) and not pit_too_close and ahead_clear:
      ch_adj = kid["col"] + delta
      if 0 <= ch_adj < 10:
        cht, chbg = self._tile_at(snap["raw"], start_room, start_row, ch_adj)
        if cht == 18 and not _chomper_safe(chbg):
          snap, _ = self._wait_chomper_safe(start_room, start_row, ch_adj)
          if not snap["kid"]["alive"]:
            return "stopped", "died"
      snap = self._turn_to(dir_str)
      last_x = snap["kid"]["x"]
      stall_ticks = 0
      self._set_key(dir_key, True)
      try:
        while self._total_ticks - t_start < max_ticks:
          self._step_ticks(1)
          snap = self._snap()
          k = snap["kid"]
          if not k["alive"]:
            return "stopped", "died"
          if k["room"] != start_room:
            return "stopped", "room_changed"
          if k["row"] != start_row:
            return "stopped", "row_changed"
          cur_t, _ = self._tile_at(snap["raw"], start_room, start_row, k["col"])
          if cur_t == 18:
            continue
          nxt_t, _ = self._tile_at(
              snap["raw"], start_room, start_row, k["col"] + delta
          )
          if k["col"] == safe_target and (
              pit_col is None or abs(pit_col - k["col"]) > 3
          ):
            break
          if (
              abs(safe_target - k["col"]) <= stop_dist
              and cur_t != 18
              and nxt_t != 18
          ):
            break
          if (
              pit_col is not None
              and abs(pit_col - k["col"]) <= pit_guard_dist
              and cur_t != 18
          ):
            break
          ch_two = k["col"] + 2 * delta
          ch_three = k["col"] + 3 * delta
          if (
              (
                  0 <= ch_three < 10
                  and self._tile_at(
                      snap["raw"], start_room, start_row, ch_three
                  )[0]
                  == 18
              )
              or (
                  0 <= ch_two < 10
                  and self._tile_at(
                      snap["raw"], start_room, start_row, ch_two
                  )[0]
                  == 18
              )
              or (0 <= k["col"] + delta < 10 and nxt_t == 18)
          ):
            break
          ahead_hazard = False
          for step_ahead in (1, 2, 3):
            ac = k["col"] + step_ahead * delta
            if not (0 <= ac < 10):
              break
            nt, nb = self._tile_at(snap["raw"], start_room, start_row, ac)
            if self._is_walk_hazard(
                snap["raw"], start_room, start_row, ac, nt
            ) or (step_ahead == 1 and _is_blocking(nt, nb)):
              ahead_hazard = True
              break
          if ahead_hazard:
            break
          if k["x"] != last_x:
            last_x = k["x"]
            stall_ticks = 0
          else:
            stall_ticks += 1
            if stall_ticks > _sec_to_ticks(0.75):
              return "stopped", "wall_hit"
      finally:
        self._set_key(dir_key, False)
      self._wait_true_idle(
          0.16
          if (fast and (pit_col is None or abs(pit_col - safe_target) >= 6))
          else 0.75
      )

    stuck_steps = 0
    best_prog_col = kid["col"]
    best_prog_x = kid["x"]
    blocked_streak = 0
    checked_gates: set[int] = set()
    while self._total_ticks - t_start < max_ticks:
      snap = self._snap()
      k = snap["kid"]
      if not k["alive"]:
        return "stopped", "died"
      if k["room"] != start_room:
        return "stopped", "room_changed"
      if k["row"] != start_row:
        return "stopped", "row_changed"
      if k["col"] == safe_target:
        cur_tile = self._tile_at(snap["raw"], start_room, start_row, k["col"])[0]
        if self._is_safe_loose_drop_target(
            snap["raw"], start_room, start_row, k["col"], target_col, cur_tile
        ):
          snap_l = self._wait_settled(1.8)
          kl = snap_l["kid"]
          if not kl["alive"]:
            return "stopped", "died"
          if kl["room"] != start_room:
            return "stopped", "room_changed"
          if kl["row"] != start_row:
            return "stopped", "row_changed"
        if k["action"] != 0 and cur_tile != 11:
          snap = self._wait_true_idle(0.45)
          k = snap["kid"]
          if not k["alive"]:
            return "stopped", "died"
          if k["room"] != start_room:
            return "stopped", "room_changed"
          if k["row"] != start_row:
            return "stopped", "row_changed"
          if k["col"] != safe_target:
            continue
        return (
            ("stopped", "pit_edge")
            if pit_clamped
            else ("reached", "reached")
        )

      step_dir = "R" if safe_target > k["col"] else "L"
      step_delta = 1 if step_dir == "R" else -1
      cur_t, cur_b = self._tile_at(snap["raw"], start_room, start_row, k["col"])
      if cur_t == 18:
        cst, crs, cw = self._cross_chomper_tile(
            start_room, start_row, k["col"], step_dir, on_tile=True
        )
        t_start += cw
        if cst != "ok":
          return cst, crs
        continue
      nt, nb = self._tile_at(
          snap["raw"], start_room, start_row, k["col"] + step_delta
      )
      at_tile_edge = _is_at_tile_edge(k, step_dir)
      if (
          self._is_walk_hazard(
              snap["raw"], start_room, start_row, k["col"] + step_delta, nt
          )
          and not self._is_safe_loose_drop_target(
              snap["raw"],
              start_room,
              start_row,
              k["col"] + step_delta,
              target_col,
              nt,
          )
          and at_tile_edge
      ):
        return "stopped", "pit_edge"
      gate_col = k["col"] + step_delta
      if nt == 4 and nb < 112 and gate_col not in checked_gates:
        checked_gates.add(gate_col)
        opened, gw = self._wait_opening_gate(start_room, start_row, gate_col)
        if opened:
          t_start += gw
        snap = self._snap()
        k = snap["kid"]
        if not k["alive"]:
          return "stopped", "died"
        if k["room"] != start_room:
          return "stopped", "room_changed"
        if k["row"] != start_row:
          return "stopped", "row_changed"
        cur_t, cur_b = self._tile_at(snap["raw"], start_room, start_row, k["col"])
        nt, nb = self._tile_at(
            snap["raw"], start_room, start_row, k["col"] + step_delta
        )
      next_blocked = (
          _is_blocking(nt, nb)
          or (nt == 4 and nb < 112)
          or (step_delta == 1 and cur_t == 4 and cur_b < 112)
          or (step_delta == -1 and nt in (7, 12))
          or (step_delta == 1 and cur_t in (7, 12))
      )
      if next_blocked and at_tile_edge:
        return "stopped", "wall_hit"

      if nt == 18:
        cst, crs, cw = self._cross_chomper_tile(
            start_room, start_row, k["col"] + step_delta, step_dir, on_tile=False
        )
        t_start += cw
        if cst != "ok":
          return cst, crs
        continue

      self._turn_to(step_dir)
      snap_p = self._snap()
      kp_now = snap_p["kid"]
      if not kp_now["alive"]:
        return "stopped", "died"
      if kp_now["room"] != start_room:
        return "stopped", "room_changed"
      if kp_now["row"] != start_row:
        return "stopped", "row_changed"
      if kp_now["col"] == safe_target:
        cur_tile = self._tile_at(
            snap_p["raw"], start_room, start_row, kp_now["col"]
        )[0]
        if self._is_safe_loose_drop_target(
            snap_p["raw"],
            start_room,
            start_row,
            kp_now["col"],
            target_col,
            cur_tile,
        ):
          snap_l = self._wait_settled(1.8)
          kl = snap_l["kid"]
          if not kl["alive"]:
            return "stopped", "died"
          if kl["room"] != start_room:
            return "stopped", "room_changed"
          if kl["row"] != start_row:
            return "stopped", "row_changed"
        return (
            ("stopped", "pit_edge")
            if pit_clamped
            else ("reached", "reached")
        )
      prev_x = kp_now["x"]
      fast_shift = (
          not self._is_walk_hazard(
              snap_p["raw"],
              start_room,
              start_row,
              kp_now["col"] + step_delta,
              nt,
          )
          and nt != 18
          and not _is_blocking(nt, nb)
      )
      final_col = kp_now["col"] + step_delta == safe_target
      if self._has_undrunk_potion_near(
          snap_p["raw"], start_room, start_row, kp_now["col"]
      ):
        self._tap_step_no_shift(step_dir, hold_s=0.08)
        self._step_ticks(_sec_to_ticks(0.14))
      elif fast_shift and fast and not final_col:
        self._careful_step(
            step_dir,
            hold_s=0.09 if safe_target in (-1, 10) else 0.14,
            shift_tail_s=0.08,
            pre_sleep_s=0.06,
        )
      elif final_col and safe_target in (0, 9):
        self._careful_step(
            step_dir,
            hold_s=0.08,
            shift_tail_s=0.40,
            pre_sleep_s=0.08,
        )
        if self._snap()["kid"]["action"] != 0:
          self._wait_settled(0.45)
      else:
        self._careful_step(step_dir, shift_tail_s=0.40)
        if self._snap()["kid"]["action"] != 0:
          self._wait_settled(0.45)
      after_k = self._snap()["kid"]
      if after_k["room"] != start_room:
        return "stopped", "room_changed"
      if after_k["action"] == 5 and next_blocked:
        self._wait_true_idle(0.35)
        return "stopped", "wall_hit"
      if after_k["col"] != best_prog_col and (
          (step_delta == 1 and after_k["col"] > best_prog_col)
          or (step_delta == -1 and after_k["col"] < best_prog_col)
      ):
        best_prog_col = after_k["col"]
        best_prog_x = after_k["x"]
        blocked_streak = 0
      elif (after_k["x"] - best_prog_x) * step_delta >= 3:
        best_prog_x = after_k["x"]
        blocked_streak = 0
      else:
        blocked_streak += 1
        if next_blocked and blocked_streak >= 2:
          self._wait_true_idle(0.35)
          return "stopped", "wall_hit"
      if after_k["x"] == prev_x or after_k["action"] == 5:
        if after_k["action"] == 5:
          self._wait_true_idle(0.35)
        stuck_steps += 1
        if stuck_steps >= 2:
          if self._is_walk_hazard(
              snap["raw"], start_room, start_row, k["col"] + step_delta, nt
          ):
            return "stopped", "pit_edge"
          return "stopped", "wall_hit"
      else:
        stuck_steps = 0

    return "timeout", "timeout"

  def _skill_step_to_edge(
      self, dir_str: str, timeout: float = 2.5
  ) -> tuple[str, str]:
    snap = self._turn_to(dir_str)
    snap = self._wait_true_idle(0.45)
    kid = snap["kid"]
    start_room = kid["room"]
    start_row = kid["row"]
    delta = 1 if dir_str == "R" else -1
    max_ticks = _sec_to_ticks(timeout)
    t_start = self._total_ticks
    stuck_steps = 0

    while self._total_ticks - t_start < max_ticks:
      snap = self._snap()
      k = snap["kid"]
      if not k["alive"]:
        return "stopped", "died"
      if k["room"] != start_room:
        return "stopped", "room_changed"
      if k["row"] != start_row:
        return "stopped", "row_changed"

      cur_t, _ = self._tile_at(snap["raw"], start_room, start_row, k["col"])
      if cur_t in (0, 2, 9):
        return "ok", "pit_edge"

      nt, nb = self._tile_at(snap["raw"], start_room, start_row, k["col"] + delta)
      x_in_tile = (k["x"] - 58) % 14
      at_edge = (dir_str == "R" and x_in_tile >= 11) or (
          dir_str == "L" and x_in_tile <= 6
      )
      if nt in (0, 2, 6, 9) and at_edge:
        return "ok", "pit_edge"
      if _is_blocking(nt, nb) and at_edge:
        return "ok", "wall_or_gate"

      prev_x = k["x"]
      self._careful_step(dir_str, hold_s=0.08, shift_tail_s=0.40)
      after_k = self._wait_true_idle(0.45)["kid"]
      if not after_k["alive"]:
        return "stopped", "died"
      if after_k["room"] != start_room:
        return "stopped", "room_changed"
      if after_k["row"] != start_row:
        return "stopped", "row_changed"
      if after_k["x"] == prev_x:
        if nt in (0, 2, 6, 9):
          return "ok", "pit_edge"
        stuck_steps += 1
        if stuck_steps >= 2:
          if _is_blocking(nt, nb):
            return "ok", "wall_or_gate"
          return "ok", "stopped_at_edge"
      else:
        stuck_steps = 0

    return "timeout", "timeout"

  def _skill_climb_ledge(
      self, dir_str: str, retries: int = 2
  ) -> tuple[str, str, dict[str, Any]]:
    del retries
    snap = self._sheathe_if_drawn()
    if snap["kid"]["action"] != 0 or snap["kid"]["fall_y"] != 0:
      snap = self._wait_settled(0.45)
    k0 = snap["kid"]
    start_room = k0["room"]
    start_row = k0["row"]
    start_x = k0["x"]
    opp_dir = "L" if dir_str == "R" else "R"

    def _telemetry(
        climbed: bool, attempts_used: int, kid_now: Mapping[str, Any]
    ) -> dict[str, Any]:
      return {
          "ok": bool(climbed),
          "climbed": bool(climbed),
          "attempts": attempts_used,
          "start_x": start_x,
          "end_x": kid_now["x"],
          "start_row": start_row,
          "end_row": kid_now["row"],
          "room": kid_now["room"],
      }

    if start_row < 0:
      return "failed", "no_climbable_ledge", _telemetry(False, 0, k0)

    if start_row == 0:
      above_room = snap["links"]["up"]
      if not (1 <= above_room <= 24):
        return "failed", "no_climbable_ledge", _telemetry(False, 0, k0)
      above_row = 2
    else:
      above_room = start_room
      above_row = start_row - 1

    side_room = snap["links"].get("left" if dir_str == "L" else "right", 0)
    below_room = snap["links"].get("down", 0)

    def _did_climb(s: Mapping[str, Any]) -> bool:
      k = s["kid"]
      dr = s.get("drawn_room", k["room"])
      return (
          (dr == start_room and k["room"] == start_room and k["row"] < start_row)
          or (
              start_row == 0
              and (k["room"] == above_room or dr == above_room)
          )
          or (
              side_room > 0
              and (k["room"] == side_room or dr == side_room)
              and k["row"] < start_row
          )
      )

    def _did_fall(s: Mapping[str, Any]) -> bool:
      if _did_climb(s):
        return False
      k = s["kid"]
      dr = s.get("drawn_room", k["room"])
      if k["row"] > start_row or (
          below_room > 0 and (dr == below_room or k["room"] == below_room)
      ):
        return True
      return (
          dr != start_room
          and k["room"] != start_room
          and dr not in (side_room, above_room)
      )

    best_launch = None
    best_score = (9, 99)
    for c in range(-1, 11):
      ta, ba = self._tile_at(snap["raw"], above_room, above_row, c)
      ch_a = _tile_char(ta, ba)
      if ta in (0, 2, 9, 12, 20) or ch_a == "G" or _is_blocking(ta, ba):
        continue
      launch_c = c + 1 if dir_str == "L" else c - 1
      if not (0 <= launch_c < 10):
        continue
      t_head, _ = self._tile_at(snap["raw"], above_room, above_row, launch_c)
      if t_head not in ((0, 9, 11) if start_row == 0 else (0, 9)):
        continue
      t_floor, b_floor = self._tile_at(
          snap["raw"], start_room, start_row, launch_c
      )
      if (
          not (launch_c == k0["col"] and k0["action"] == 0)
          and (t_floor in (0, 2, 9) or _is_blocking(t_floor, b_floor))
      ):
        if t_floor in (0, 9) and 0 <= c < 10:
          t_self, b_self = self._tile_at(snap["raw"], start_room, start_row, c)
          if t_self not in (0, 2, 9) and not _is_blocking(t_self, b_self):
            launch_c = c
          else:
            continue
        else:
          continue
      lo, hi = min(k0["col"], launch_c), max(k0["col"], launch_c)
      path_clear = True
      for pc in range(lo, hi + 1):
        if pc == k0["col"]:
          continue
        pt, pb = self._tile_at(snap["raw"], start_room, start_row, pc)
        if pt in (0, 2, 9) or _is_blocking(pt, pb):
          path_clear = False
          break
      if not path_clear:
        continue
      in_dir = (
          0
          if (
              (dir_str == "L" and launch_c <= k0["col"])
              or (dir_str == "R" and launch_c >= k0["col"])
          )
          else 1
      )
      score = (in_dir, abs(launch_c - k0["col"]))
      if score < best_score:
        best_score = score
        best_launch = (launch_c, c)

    if best_launch is None:
      return "failed", "no_climbable_ledge", _telemetry(False, 0, k0)

    best_launch_c, ledge_c = best_launch
    if k0["col"] != best_launch_c:
      self._skill_walk_to(best_launch_c, timeout=2.5)
      self._wait_settled(0.25)

    t_wall, b_wall = self._tile_at(snap["raw"], start_room, start_row, ledge_c)
    wall_flush = best_launch_c != ledge_c and _is_blocking(t_wall, b_wall)
    flush_r = 6 if wall_flush else 9
    flush_l = 7 if wall_flush else 3

    for _ in range(3):
      k_pre = self._snap()["kid"]
      if not (k_pre["alive"] and k_pre["row"] == start_row):
        break
      if best_launch_c != ledge_c and k_pre["col"] == ledge_c:
        self._turn_to(opp_dir)
        self._careful_step(opp_dir, hold_s=0.08)
        self._wait_true_idle(0.70)
        continue
      if k_pre["col"] != best_launch_c:
        break
      xin_pre = (k_pre["x"] - 58) % 14
      if best_launch_c == ledge_c:
        nt_opp, _ = self._tile_at(
            snap["raw"],
            start_room,
            start_row,
            best_launch_c + (-1 if opp_dir == "L" else 1),
        )
        hi_lim = 7 if nt_opp in (0, 2, 9) else 9
        lo_lim = 6 if nt_opp in (0, 2, 9) else 4
        if (dir_str == "L" and xin_pre >= hi_lim) or (
            dir_str == "R" and xin_pre <= lo_lim
        ):
          break
        self._turn_to(opp_dir)
        self._careful_step(opp_dir, hold_s=0.08)
        self._wait_true_idle(0.70)
      else:
        if (dir_str == "R" and xin_pre >= flush_r) or (
            dir_str == "L" and xin_pre <= flush_l
        ):
          break
        self._turn_to(dir_str)
        self._careful_step(dir_str, hold_s=0.08)
        self._wait_true_idle(0.70)
        k_chk = self._snap()["kid"]
        if k_chk["col"] == ledge_c:
          self._turn_to(opp_dir)
          self._careful_step(opp_dir, hold_s=0.08)
          self._wait_true_idle(0.70)
          break

    def _try_up() -> tuple[str, dict[str, Any]]:
      self._turn_to(dir_str)
      self._set_key("UP", True)
      try:
        for _ in range(_sec_to_ticks(1.3)):
          self._step_ticks(1)
          s = self._snap()
          if not s["kid"]["alive"]:
            return "died", s
          if _did_climb(s):
            break
      finally:
        self._set_key("UP", False)

      climbed = False
      settled_streak = 0
      min_wait = _sec_to_ticks(0.35)
      for tick_i in range(_sec_to_ticks(1.25)):
        self._step_ticks(1)
        s = self._snap()
        k = s["kid"]
        if not k["alive"]:
          return "died", s
        if _did_fall(s):
          return "fell", s
        if _did_climb(s):
          climbed = True
          break
        if k["action"] in (0, 1) and k["fall_y"] == 0 and tick_i >= min_wait:
          settled_streak += 1
          if settled_streak >= 2:
            break
        else:
          settled_streak = 0
      if climbed:
        s = self._wait_settled(0.55)
        if not s["kid"]["alive"]:
          return "died", s
        if _did_climb(s):
          return "climbed", s
      s_end = self._wait_settled(0.35)
      if not s_end["kid"]["alive"]:
        return "died", s_end
      if _did_climb(s_end):
        return "climbed", s_end
      if _did_fall(s_end):
        return "fell", s_end
      return "unchanged", s_end

    k_pre = self._snap()["kid"]
    if start_row == 0 and best_launch_c == ledge_c:
      bump_c = best_launch_c + (1 if dir_str == "L" else -1)
      if (
          0 <= bump_c < 10
          and self._tile_at(snap["raw"], above_room, above_row, bump_c)[0]
          == 11
      ):
        bump_dir = "R" if bump_c > best_launch_c else "L"
        self._turn_to(bump_dir)
        for _ in range(2):
          kb = self._snap()["kid"]
          xb = (kb["x"] - 58) % 14
          if kb["col"] == best_launch_c and (
              (bump_dir == "R" and xb >= 8) or (bump_dir == "L" and xb <= 5)
          ):
            break
          self._careful_step(bump_dir, hold_s=0.08)
          self._wait_settled(0.30)
        self._set_key("UP", True)
        self._step_ticks(_sec_to_ticks(0.55))
        self._set_key("UP", False)
        self._wait_settled(0.70)
        k_pre = self._snap()["kid"]

    attempts = 0
    xin0 = (k_pre["x"] - 58) % 14
    retry_pair = (
        (opp_dir, dir_str)
        if ((dir_str == "L" and xin0 <= 3) or (dir_str == "R" and xin0 >= 10))
        else (dir_str, opp_dir)
    )
    for step_dir in (None, retry_pair[0], retry_pair[1]):
      if step_dir is not None:
        k_cur = self._snap()["kid"]
        if best_launch_c != ledge_c and k_cur["col"] == ledge_c:
          step_dir = opp_dir
        sd = -1 if step_dir == "L" else 1
        next_tid, next_bg = self._tile_at(
            snap["raw"], start_room, start_row, k_cur["col"] + sd
        )
        x_in = (k_cur["x"] - 58) % 14
        near_edge = (step_dir == "R" and x_in >= 10) or (
            step_dir == "L" and x_in <= 3
        )
        near_pit = (step_dir == "R" and x_in >= 7) or (
            step_dir == "L" and x_in <= 6
        )
        if next_tid in (0, 2, 9) and near_pit:
          continue
        if step_dir == dir_str and (
            k_cur["col"] == ledge_c
            or (_is_blocking(next_tid, next_bg) and near_edge)
        ):
          continue
        if (
            best_launch_c != ledge_c
            and step_dir == dir_str
            and k_cur["col"] == best_launch_c
            and (
                (dir_str == "R" and x_in >= flush_r)
                or (dir_str == "L" and x_in <= flush_l)
            )
        ):
          continue
        proj_c = k_cur["col"] + (sd if near_edge else 0)
        if not (
            best_launch_c != ledge_c
            and k_cur["col"] == ledge_c
            and step_dir == opp_dir
        ):
          if proj_c != best_launch_c and abs(proj_c - best_launch_c) >= abs(
              k_cur["col"] - best_launch_c
          ):
            continue
        self._turn_to(step_dir)
        self._careful_step(step_dir, hold_s=0.08)
        self._wait_true_idle(0.70)
        if best_launch_c != ledge_c and self._snap()["kid"]["col"] == ledge_c:
          self._turn_to(opp_dir)
          self._careful_step(opp_dir, hold_s=0.08)
          self._wait_true_idle(0.70)
      attempts += 1
      res, snap_now = _try_up()
      if res == "died":
        return "failed", "died", _telemetry(False, attempts, snap_now["kid"])
      if res == "fell":
        return "failed", "fell", _telemetry(False, attempts, snap_now["kid"])
      if res == "climbed":
        return "ok", "climbed", _telemetry(True, attempts, snap_now["kid"])

    final_s = self._wait_settled(0.35)
    if not final_s["kid"]["alive"]:
      return "failed", "died", _telemetry(False, attempts, final_s["kid"])
    if _did_climb(final_s):
      return "ok", "climbed", _telemetry(True, attempts, final_s["kid"])
    if _did_fall(final_s):
      return "failed", "fell", _telemetry(False, attempts, final_s["kid"])
    return "failed", "max_retries", _telemetry(False, attempts, final_s["kid"])

  def _skill_safe_hang_drop(
      self, dir_str: str, timeout: float = 5.0
  ) -> tuple[str, str]:
    snap = self._sheathe_if_drawn()
    k0 = snap["kid"]
    start_room = k0["room"]
    dr0 = snap["drawn_room"]
    start_row = k0["row"]
    delta = 1 if dir_str == "R" else -1
    away_dir = "L" if dir_str == "R" else "R"

    if (k0["col"] == -1 and dir_str == "R") or (
        k0["col"] == 10 and dir_str == "L"
    ):
      tc = 0 if k0["col"] == -1 else 9
      t_pit, _ = self._tile_at(snap["raw"], dr0, start_row, tc)
      if t_pit in (0, 9) and start_row in (0, 1):
        t_below, b_below = self._tile_at(snap["raw"], dr0, start_row + 1, tc)
        if t_below not in (0, 2, 9, 11, 20) and not _is_blocking(t_below, b_below):
          self._turn_to(dir_str)
          dkey = "RIGHT" if dir_str == "R" else "LEFT"
          self._set_key(dkey, True)
          self._step_ticks(_sec_to_ticks(0.68))
          self._set_key(dkey, False)
          snap = self._wait_settled(0.85)
          ak = snap["kid"]
          if not ak["alive"]:
            return "failed", "died"
          if ak["row"] > start_row:
            return "ok", "dropped"

    cur_tid, _ = self._tile_at(snap["raw"], start_room, start_row, k0["col"])
    pit_col = k0["col"] if cur_tid in (0, 9) else None
    if pit_col is None:
      scan_cols = (
          range(k0["col"] - 1, -1, -1)
          if dir_str == "L"
          else range(k0["col"] + 1, 10)
      )
      for c in scan_cols:
        tid, bg = self._tile_at(snap["raw"], start_room, start_row, c)
        if tid in (0, 9):
          pit_col = c
          break
        if tid == 2 or _is_blocking(tid, bg):
          break
    if pit_col is None:
      return "failed", "no_pit_on_row"

    max_ticks = _sec_to_ticks(timeout)
    t_start = self._total_ticks
    edge_col = pit_col - delta
    if k0["col"] != edge_col and k0["col"] != pit_col:
      self._skill_walk_to(edge_col, timeout=min(2.5, timeout))
      self._wait_true_idle(0.40)

    snap = self._turn_to(dir_str)
    snap = self._wait_true_idle(0.45)
    for _ in range(5):
      if self._total_ticks - t_start >= max_ticks:
        break
      k = snap["kid"]
      if not k["alive"]:
        return "failed", "died"
      if k["row"] > start_row or k["room"] != start_room:
        self._wait_settled(0.8)
        snap = self._snap()
        return ("ok", "dropped") if snap["kid"]["alive"] else ("failed", "died")
      cur_t, _ = self._tile_at(snap["raw"], start_room, start_row, k["col"])
      if cur_t in (0, 2, 9) or k["col"] == pit_col:
        break
      rel_x = k["x"] - (58 + edge_col * 14)
      if k["col"] == edge_col and (
          (dir_str == "L" and rel_x <= 5)
          or (dir_str == "R" and rel_x >= 22)
      ):
        break
      prev_x = k["x"]
      self._careful_step(dir_str, hold_s=0.10, shift_tail_s=0.30)
      snap = self._wait_true_idle(0.45)
      ak = snap["kid"]
      if ak["x"] == prev_x and ak["col"] == edge_col:
        break

    k = snap["kid"]
    if not k["alive"]:
      return "failed", "died"
    if k["row"] > start_row or k["room"] != start_room:
      self._wait_settled(0.8)
      snap = self._snap()
      return ("ok", "dropped") if snap["kid"]["alive"] else ("failed", "died")

    for attempt in range(3):
      if self._total_ticks - t_start >= max_ticks:
        break
      snap = self._turn_to(away_dir)
      snap = self._wait_true_idle(0.50)
      if snap["kid"]["dir"] != away_dir:
        snap = self._turn_to(away_dir)
        snap = self._wait_true_idle(0.50)
      k0 = snap["kid"]
      if not k0["alive"]:
        return "failed", "died"
      if k0["row"] > start_row or k0["room"] != start_room:
        self._wait_settled(0.8)
        snap = self._snap()
        return ("ok", "dropped") if snap["kid"]["alive"] else ("failed", "died")
      cur_room = k0["room"]
      cur_row = k0["row"]
      start_y = k0["y"]

      hung = False
      climbing = False
      unsafe_drop = False
      self._set_key("LEFTSHIFT", True)
      self._step_ticks(1)
      self._set_key("DOWN", True)
      try:
        down_released = False
        hang_ticks = _sec_to_ticks(0.90)
        rel_ticks = _sec_to_ticks(0.55)
        for ht in range(hang_ticks):
          self._step_ticks(1)
          snap = self._snap()
          k = snap["kid"]
          if not k["alive"]:
            return "failed", "died"
          if (
              k["action"] in (1, 2, 3, 6)
              or k["row"] > cur_row
              or k["room"] != cur_room
          ):
            climbing = True
          if not down_released and (climbing or ht >= rel_ticks):
            self._set_key("DOWN", False)
            down_released = True
          if k["action"] in (2, 6):
            hung = True
            self._step_ticks(1)
            break
        if hung and start_row == 2:
          snap = self._snap()
          k = snap["kid"]
          room_below = (
              k["room"]
              if k["room"] != start_room
              else snap["links"]["down"]
          )
          t0, _ = self._tile_at(snap["raw"], room_below, 0, pit_col)
          t1, bg1 = self._tile_at(snap["raw"], room_below, 1, pit_col)
          t2, bg2 = self._tile_at(snap["raw"], room_below, 2, pit_col)
          r1_safe = (
              t1 not in (0, 2, 9, 11) and not _is_blocking(t1, bg1)
          ) or (
              t1 in (0, 9)
              and k["room"] == room_below
              and int(snap.get("hitp_curr", 0) or 0) >= 2
              and t2 not in (0, 2, 9, 11)
              and not _is_blocking(t2, bg2)
          )
          gf = snap["guard_full"]
          guard_danger = (
              gf["alive"]
              and gf["room"] == room_below
              and gf["row"] in ((0,) if t0 not in (0, 2, 9, 11) else (0, 1))
              and snap["have_sword"] == 0
          )
          feather_active = int(snap.get("is_feather_fall", 0) or 0) > 0
          if (
              room_below <= 0
              or t0 in (2, 11)
              or (t0 in (0, 9) and not r1_safe and not feather_active)
              or guard_danger
          ):
            unsafe_drop = True
            self._set_key("UP", True)
            try:
              for _ in range(_sec_to_ticks(1.8)):
                self._step_ticks(1)
                pk = self._snap()["kid"]
                if not pk["alive"]:
                  return "failed", "died"
                if self._held["LEFTSHIFT"] and pk["action"] not in (2, 6):
                  self._set_key("LEFTSHIFT", False)
                if (
                    pk["room"] == start_room
                    and pk["row"] == start_row
                    and pk["action"] == 0
                ):
                  break
            finally:
              self._set_key("UP", False)
              self._set_key("LEFTSHIFT", False)
      finally:
        self._set_key("DOWN", False)
        self._set_key("LEFTSHIFT", False)

      if unsafe_drop:
        snap = self._wait_true_idle(0.35)
        return (
            ("failed", "died")
            if not snap["kid"]["alive"]
            else ("stopped", "unsafe_drop_aborted")
        )

      snap = self._snap()
      k = snap["kid"]
      if not k["alive"]:
        return "failed", "died"

      if hung and start_row == 0 and k["alive"]:
        t1_p, _ = self._tile_at(snap["raw"], start_room, 1, pit_col)
        t2_p, _ = self._tile_at(snap["raw"], start_room, 2, pit_col)
        t2_s, b2_s = self._tile_at(snap["raw"], start_room, 2, edge_col)
        if (
            t1_p in (0, 9)
            and t2_p in (0, 9)
            and t2_s not in (0, 2, 9, 11)
            and not _is_blocking(t2_s, b2_s)
        ):
          try:
            self._step_ticks(2)
            self._set_key("LEFTSHIFT", True)
            up_grab = False
            for _ in range(30):
              self._step_ticks(1)
              kg = self._snap()["kid"]
              if not kg["alive"]:
                return "failed", "died"
              if kg["action"] in (2, 6) and not up_grab:
                self._set_key("UP", True)
                up_grab = True
              elif up_grab and kg["action"] not in (2, 6):
                self._set_key("UP", False)
                self._set_key("LEFTSHIFT", False)
                up_grab = False
                if kg["action"] == 0 and kg["fall_y"] == 0:
                  return "ok", "dropped"
              elif kg["action"] == 0 and kg["fall_y"] == 0 and kg["row"] >= 2:
                return "ok", "dropped"
          finally:
            self._set_key("UP", False)
            self._set_key("LEFTSHIFT", False)

      if (
          hung
          or climbing
          or k["row"] > cur_row
          or k["room"] != cur_room
          or k["y"] > start_y + 8
      ):
        drop_wait_s = 8.0 if int(snap.get("is_feather_fall", 0) or 0) > 0 else 2.2
        for _ in range(_sec_to_ticks(drop_wait_s)):
          self._step_ticks(1)
          snap = self._snap()
          k = snap["kid"]
          if not k["alive"]:
            return "failed", "died"
          if (
              (k["row"] > cur_row or k["room"] != cur_room)
              and k["action"] == 0
              and k["fall_y"] == 0
          ):
            self._step_ticks(1)
            snap = self._snap()
            return (
                ("ok", "dropped") if snap["kid"]["alive"] else ("failed", "died")
            )

        settle_s = 4.0 if int(snap.get("is_feather_fall", 0) or 0) > 0 else 0.8
        snap = self._wait_settled(settle_s)
        k = snap["kid"]
        if not k["alive"]:
          return "failed", "died"
        if k["row"] > cur_row or k["room"] != cur_room:
          return "ok", "dropped"

      self._wait_true_idle(0.50)
      if attempt < 2:
        self._turn_to(dir_str)
        snap_cur = self._wait_true_idle(0.40)
        kc = snap_cur["kid"]
        if (
            kc["alive"]
            and kc["row"] == start_row
            and kc["room"] == start_room
        ):
          if kc["col"] != edge_col and kc["col"] != pit_col:
            self._skill_walk_to(edge_col, timeout=1.5)
            self._turn_to(dir_str)
            kc = self._wait_true_idle(0.40)["kid"]
          if kc["col"] == edge_col:
            rel_x = kc["x"] - (58 + edge_col * 14)
            at_lip = (dir_str == "L" and rel_x <= 5) or (
                dir_str == "R" and rel_x >= 22
            )
            if not at_lip:
              self._careful_step(dir_str, hold_s=0.10, shift_tail_s=0.30)
              self._wait_true_idle(0.45)

    return "failed", "did_not_drop"

  def _midair_grab_and_climb(
      self,
      start_room: int,
      start_row: int,
      grab_timeout: float,
      land_ticks_from_now: int,
  ) -> tuple[int | None, int | None]:
    grab_act = None
    hang_x = None
    t0 = self._total_ticks
    for _ in range(_sec_to_ticks(grab_timeout)):
      hang_k = self._snap()["kid"]
      if not hang_k["alive"]:
        break
      if hang_k["action"] == 4 and hang_k["fall_y"] >= 30:
        break
      if hang_k["room"] == start_room and hang_k["row"] >= start_row + 2:
        break
      if hang_k["action"] in (2, 6):
        grab_act = hang_k["action"]
        hang_x = hang_k["x"]
        break
      if (
          hang_k["action"] == 0
          and hang_k["fall_y"] == 0
          and (
              (hang_k["room"] == start_room and hang_k["row"] > start_row)
              or (self._total_ticks - t0 >= land_ticks_from_now)
          )
      ):
        grab_act = 0
        break
      self._step_ticks(1)
    hang_k = self._snap()["kid"]
    if hang_k["action"] in (2, 6):
      grab_act = hang_k["action"]
      hang_x = hang_k["x"]
      self._set_key("UP", True)
      try:
        for _ in range(_sec_to_ticks(2.5)):
          self._step_ticks(1)
          ck = self._snap()["kid"]
          if (
              not ck["alive"]
              or (ck["room"] == start_room and ck["row"] >= start_row + 2)
              or ck["action"] == 4
          ):
            break
          if ck["action"] == 0 and ck["curr_seq"] == 6563:
            break
      finally:
        self._set_key("UP", False)
    return grab_act, hang_x

  def _skill_running_jump(
      self, dir_str: str, timeout: float = 4.0, fast: bool = False
  ) -> tuple[str, str]:
    dir_key = "RIGHT" if dir_str == "R" else "LEFT"
    delta = 1 if dir_str == "R" else -1
    snap = self._sheathe_if_drawn()
    if snap["kid"]["action"] != 0 or snap["kid"]["curr_seq"] != 6563:
      snap = self._wait_true_idle(0.65)
    k = snap["kid"]
    if not k["alive"]:
      return "failed", "died"
    start_room = k["room"]
    start_row = k["row"]
    start_col = k["col"]
    if start_col < 0 and k["x"] >= 140:
      start_col = min(9, max(0, (k["x"] - 58) // 14))

    pit_col = None
    for d in range(0, 10):
      c = start_col + d * delta
      tid, bg = self._tile_at(snap["raw"], start_room, start_row, c)
      if tid == 13:
        pit_col = c
        break
      if tid in (0, 9, 11) or (d > 0 and tid == 6):
        if tid == 11 and all(
            0 <= c + kp * delta < 10
            and self._tile_at(snap["raw"], start_room, start_row, c + kp * delta)[
                0
            ]
            in (0, 9, 11)
            for kp in (1, 2, 3, 4)
        ):
          continue
        pit_col = c
        break
      if d > 0 and _is_blocking(tid, bg):
        break

    edge_col = None
    pit_w = 0
    short_runway = False
    has_close_plate_ahead = False
    adj_runway_room = 0
    opp_dir = "L" if dir_str == "R" else "R"
    if pit_col is not None:
      if pit_col == start_col:
        edge_col = (
            start_col - delta if 0 <= start_col - delta < 10 else start_col
        )
      else:
        edge_col = pit_col - delta
      pit_tid_0 = self._tile_at(snap["raw"], start_room, start_row, pit_col)[0]
      pit_is_plate = pit_tid_0 == 6
      pit_is_mirror = pit_tid_0 == 13
      for pw in range(1, 6):
        pt_w, _ = self._tile_at(
            snap["raw"], start_room, start_row, edge_col + pw * delta
        )
        if (
            pt_w in (0, 2, 9, 11)
            or (pit_is_plate and pt_w == 6)
            or (pit_is_mirror and pt_w == 13)
        ):
          pit_w += 1
        else:
          break

      has_close_plate_ahead = False
      for ahead in range(1, 5):
        ac = edge_col + ahead * delta
        if (
            0 <= ac < 10
            and self._tile_at(snap["raw"], start_room, start_row, ac)[0] == 6
        ):
          has_close_plate_ahead = True
          break

      max_back = edge_col
      for bstep in range(1, 5 if pit_is_mirror else 4):
        cand = edge_col - bstep * delta
        if not (0 <= cand < 10):
          break
        bt, bbg = self._tile_at(snap["raw"], start_room, start_row, cand)
        if bt in (0, 2, 9, 11) or _is_blocking(bt, bbg):
          break
        max_back = cand
      wall_behind = (
          max_back in (0, 9)
          and snap["links"].get("left" if max_back == 0 else "right", 0) == 0
      ) or _is_blocking(
          *self._tile_at(snap["raw"], start_room, start_row, max_back - delta)
      )
      short_runway = abs(max_back - edge_col) <= 1 and wall_behind
      if short_runway:
        if k["col"] != edge_col:
          self._skill_walk_to(edge_col, timeout=min(2.0, timeout))
          snap = self._wait_true_idle(0.45)
          k = snap["kid"]
          if not k["alive"]:
            return "failed", "died"
          if k["room"] != start_room:
            return "stopped", "room_changed"
          if k["row"] != start_row:
            return "stopped", "row_changed"
        snap = self._turn_to(dir_str)
        snap = self._wait_true_idle(0.45)
        k = snap["kid"]
        prev_lip_x = k["x"]
        for _ in range(8):
          if not k["alive"]:
            return "failed", "died"
          if k["room"] != start_room or k["row"] != start_row:
            return (
                "stopped",
                "room_changed" if k["room"] != start_room else "row_changed",
            )
          self._careful_step(dir_str, hold_s=0.12, shift_tail_s=0.25)
          snap = self._wait_true_idle(0.65)
          k = snap["kid"]
          if not k["alive"]:
            return "failed", "died"
          if k["room"] != start_room or k["row"] != start_row:
            return (
                "stopped",
                "room_changed" if k["room"] != start_room else "row_changed",
            )
          if k["action"] == 0 and k["x"] == prev_lip_x and k["col"] == edge_col:
            break
          prev_lip_x = k["x"]

        self._set_key("UP", True)
        self._set_key(dir_key, True)
        try:
          self._step_ticks(_sec_to_ticks(0.22))
          self._set_key("UP", False)
          self._set_key("LEFTSHIFT", True)
          self._set_key(dir_key, False)
          self._midair_grab_and_climb(
              start_room,
              start_row,
              1.50 if not fast else 1.25,
              _sec_to_ticks(0.65),
          )
        finally:
          self._release_all()

        self._wait_true_idle(1.0)
        final_k = self._snap()["kid"]
        if not final_k["alive"]:
          return "failed", "died"
        if final_k["row"] > start_row and final_k["room"] == start_room:
          return "ok", "jumped_dropped_row"
        return "ok", "jumped"

      runway_behind = (k["col"] - edge_col) * (-delta)
      edge_px = 58 + (edge_col + (1 if dir_str == "L" else 0)) * 14
      already_far_on_r2 = (
          not pit_is_mirror
          and runway_behind == 2
          and abs(k["x"] - edge_px)
          >= (20 if pit_w >= 3 else (14 if fast else 20))
          and pit_w <= 3
      )
      if runway_behind < (4 if pit_is_mirror else 3) and not already_far_on_r2:
        back_col = (
            edge_col - 2 * delta
            if (fast and pit_w >= 4 and not pit_is_mirror and abs(max_back - edge_col) >= 2)
            else max_back
        )
        no_link = (
            back_col in (0, 9)
            and snap["links"].get("left" if back_col == 0 else "right", 0) == 0
        )
        bt_0, bbg_0 = (
            self._tile_at(snap["raw"], start_room, start_row, back_col)
            if back_col in (0, 9)
            else (0, 0)
        )
        walk_col = (
            back_col
            if (no_link and not _is_blocking(bt_0, bbg_0))
            else (8 if back_col == 9 else (1 if back_col == 0 else back_col))
        )
        if walk_col != k["col"] and not (
            fast and back_col in (0, 9) and abs(k["x"] - edge_px) >= 10
        ):
          self._skill_walk_to(walk_col, timeout=2.0, fast=fast)
          snap = self._wait_true_idle(0.25 if fast else 0.55)
          if not snap["kid"]["alive"]:
            return "failed", "died"
          if snap["kid"]["room"] != start_room:
            return "stopped", "room_changed"
          if snap["kid"]["row"] != start_row:
            return "stopped", "row_changed"
        if back_col in (0, 9):
          b_opp = "R" if back_col == 9 else "L"
          bt_0, bbg_0 = self._tile_at(snap["raw"], start_room, start_row, back_col)
          bt_safe = bt_0 not in (0, 2, 9, 11) and not _is_blocking(bt_0, bbg_0)
          adj_b_col = -1 if back_col == 0 else 10
          adj_bt, adj_bbg = self._tile_at(
              snap["raw"], start_room, start_row, adj_b_col
          )
          adj_safe = (
              (not no_link)
              and adj_bt not in (0, 2, 9, 11)
              and not _is_blocking(adj_bt, adj_bbg)
          )
          edge_wall = no_link or _is_blocking(adj_bt, adj_bbg)
          adj_target_rm = snap["links"].get(
              "left" if back_col == 0 else "right", 0
          )
          need_adj_runway = (
              bt_safe
              and adj_safe
              and (
                  (back_col == 0 and abs(edge_px - 66) < 28)
                  or (back_col == 9 and abs(edge_px - 190) < 28)
              )
          )
          max_rx = (
              (196 if (no_link and not _is_blocking(bt_0, bbg_0)) else 195)
              if edge_wall
              else (
                  206
                  if need_adj_runway
                  else (190 if (bt_safe and adj_safe) else 179)
              )
          )
          min_lx = (
              (58 if (no_link and not _is_blocking(bt_0, bbg_0)) else 60)
              if edge_wall
              else (
                  58
                  if (no_link and not _is_blocking(bt_0, bbg_0))
                  else (
                      50
                      if need_adj_runway
                      else (66 if (bt_safe and adj_safe) else 72)
                  )
              )
          )
          prev_bx = None
          stuck_b = 0
          self._turn_to(b_opp)
          self._wait_true_idle(0.45)
          for _ in range(8):
            k_b = self._snap()["kid"]
            if (
                k_b["room"] != start_room
                or (b_opp == "R" and k_b["x"] >= max_rx)
                or (b_opp == "L" and k_b["x"] <= min_lx)
                or (
                    fast
                    and abs(k_b["x"] - edge_px)
                    >= (42 if pit_is_mirror else 30)
                )
            ):
              break
            if prev_bx is not None and k_b["x"] == prev_bx:
              stuck_b += 1
              if stuck_b >= 2:
                break
            elif prev_bx is not None:
              stuck_b = 0
            prev_bx = k_b["x"]
            if self._has_undrunk_potion_near(
                snap["raw"], start_room, start_row, k_b["col"]
            ):
              self._tap_step_no_shift(b_opp, hold_s=0.12)
            else:
              self._careful_step(b_opp, hold_s=0.12)
            snap = self._wait_true_idle(0.45)
            if snap["kid"]["room"] != start_room:
              if (
                  adj_safe
                  and snap["kid"]["room"] == adj_target_rm
                  and snap["kid"]["row"] == start_row
                  and snap["kid"]["alive"]
              ):
                adj_runway_room = snap["kid"]["room"]
                break
              return "stopped", "room_changed"
      edge_x = 58 + (edge_col + (1 if dir_str == "L" else 0)) * 14
      if not short_runway and not (
          fast
          and abs(self._snap()["kid"]["x"] - edge_x)
          >= (42 if pit_is_mirror else (26 if pit_w >= 4 else 28))
      ):
        far_c = edge_col - 4 * delta
        far_ok = 0 <= far_c < 10
        if far_ok:
          ft, fbg = self._tile_at(snap["raw"], start_room, start_row, far_c)
          far_ok = ft not in (0, 2, 9, 11) and not _is_blocking(ft, fbg)
        for _ in range(2):
          k_cur = self._snap()["kid"]
          if (
              k_cur["room"] != start_room
              or abs(k_cur["x"] - edge_x) >= (44 if pit_is_mirror else 32)
              or not far_ok
          ):
            break
          if (opp_dir == "R" and k_cur["x"] >= 188) or (
              opp_dir == "L" and k_cur["x"] <= 68
          ):
            break
          self._turn_to(opp_dir)
          self._careful_step(opp_dir, hold_s=0.10)
          snap_step = self._wait_true_idle(0.20 if fast else 0.35)
          if snap_step["kid"]["room"] != start_room:
            return "stopped", "room_changed"

    if short_runway:
      snap = self._turn_to(opp_dir)
      snap = self._wait_true_idle(0.20 if fast else 0.40)
    else:
      snap = self._turn_to(dir_str)
      if snap["kid"]["action"] != 0 or snap["kid"]["curr_seq"] != 6563:
        snap = self._wait_true_idle(0.20 if fast else 0.35)
    if snap["kid"]["room"] not in (start_room, adj_runway_room):
      return "stopped", "room_changed"
    if snap["kid"]["row"] != start_row:
      return "stopped", "row_changed"

    max_ticks = _sec_to_ticks(timeout)
    t_start = self._total_ticks
    entered_start_room = snap["kid"]["room"] == start_room
    self._set_key(dir_key, True)
    try:
      jumped = False
      while self._total_ticks - t_start < max_ticks:
        self._step_ticks(1)
        snap = self._snap()
        k = snap["kid"]
        if not k["alive"]:
          return "failed", "died"
        if k["room"] == start_room:
          entered_start_room = True
        if k["room"] == start_room and k["row"] > start_row:
          return "ok", "jumped_dropped_row"

        run_ticks = self._total_ticks - t_start
        if edge_col is not None:
          left_lip = 58 + edge_col * 14
          right_lip = 58 + (edge_col + 1) * 14
          if short_runway:
            launch_ready = (k["dir"] == dir_str) and (
                (k["room"] != start_room)
                or (dir_str == "R" and k["x"] >= right_lip + 8)
                or (dir_str == "L" and k["x"] <= left_lip + 6)
                or run_ticks >= _sec_to_ticks(1.5)
            )
          else:
            lead = (
                38
                if pit_is_mirror
                else (
                    16
                    if pit_is_plate
                    else (
                        10
                        if has_close_plate_ahead
                        else (27 if pit_w >= 4 else 24)
                    )
                )
            )
            frame_ok = (
                (k["frame"] >= 6)
                if pit_is_mirror
                else (
                    (k["frame"] >= 6)
                    if pit_w >= 4
                    else (
                        (k["frame"] >= 6)
                        if has_close_plate_ahead
                        else (k["frame"] >= (6 if pit_w <= 2 else 7))
                    )
                )
            )
            reached_edge = (
                (entered_start_room and k["room"] != start_room)
                or (
                    entered_start_room
                    and run_ticks >= _sec_to_ticks(0.25)
                    and k["action"] == 1
                    and frame_ok
                    and (
                        (dir_str == "L" and k["x"] <= left_lip + lead)
                        or (dir_str == "R" and k["x"] >= right_lip - lead)
                    )
                )
                or (
                    entered_start_room
                    and (
                        (dir_str == "L" and k["x"] <= left_lip + 2)
                        or (dir_str == "R" and k["x"] >= right_lip - 2)
                    )
                )
            )
            launch_ready = reached_edge or run_ticks >= _sec_to_ticks(2.2)
        else:
          launch_ready = run_ticks >= _sec_to_ticks(0.55)

        if launch_ready:
          base_y = k["y"]
          self._set_key("UP", True)
          for _ in range(_sec_to_ticks(0.25 if short_runway else 0.90)):
            self._step_ticks(1)
            jk = self._snap()["kid"]
            if (
                not jk["alive"]
                or jk["y"] < base_y - 1
                or (not short_runway and 39 <= jk["frame"] <= 44)
            ):
              break
            if jk["room"] == start_room and jk["row"] > start_row:
              break
          self._set_key("UP", False)
          if short_runway:
            self._step_ticks(_sec_to_ticks(0.30))
          else:
            self._step_ticks(_sec_to_ticks(0.10 if pit_w >= 4 else 0.15))
          self._set_key(dir_key, False)
          self._set_key("LEFTSHIFT", True)
          self._midair_grab_and_climb(
              start_room,
              start_row,
              0.95
              if short_runway
              else (1.05 if pit_w >= 4 else 0.70),
              _sec_to_ticks(0.25),
          )
          self._set_key("LEFTSHIFT", False)
          jumped = True
          break
      if not jumped:
        return "timeout", "timeout"
    finally:
      self._release_all()

    self._wait_settled(0.15 if fast else 0.25)
    final_k = self._snap()["kid"]
    if final_k["alive"] and final_k["row"] > start_row and (
        final_k["action"] in (3, 4, 5) or final_k["fall_y"] != 0
    ):
      final_k = self._wait_settled(0.65)["kid"]
    if not final_k["alive"]:
      return "failed", "died"
    if final_k["row"] > start_row and final_k["room"] == start_room:
      return "ok", "jumped_dropped_row"
    return "ok", "jumped"

  def _skill_standing_jump(
      self, dir_str: str, timeout: float = 4.0, fast: bool = False
  ) -> tuple[str, str]:
    dir_key = "RIGHT" if dir_str == "R" else "LEFT"
    delta = 1 if dir_str == "R" else -1
    t_start = self._total_ticks

    snap = self._sheathe_if_drawn()
    if snap["kid"]["action"] != 0:
      snap = self._wait_true_idle(0.15 if fast else 0.75)
    k = snap["kid"]
    if not k["alive"]:
      return "failed", "died"
    start_room = k["room"]
    start_row = k["row"]

    pit_c = None
    links_sj = snap["links"]
    for d in range(0, 6):
      c = k["col"] + d * delta
      if not (0 <= c < 10):
        if not (
            (c < 0 and links_sj["left"] > 0 and c >= -3)
            or (c >= 10 and links_sj["right"] > 0 and c <= 12)
        ):
          break
      tid, bg = self._tile_at(snap["raw"], start_room, start_row, c)
      if tid in (0, 2, 9) or (d > 0 and tid in (6, 11)):
        pit_c = c
        break
      if d > 0 and _is_blocking(tid, bg):
        break

    pit_tid = None
    narrow_island = False
    is_two_tile = (
        pit_c is not None
        and (-3 <= pit_c + delta <= 12)
        and self._tile_at(snap["raw"], start_room, start_row, pit_c + delta)[0]
        in (0, 2, 9, 11)
    )
    if pit_c is not None and pit_c != k["col"]:
      pit_tid = self._tile_at(snap["raw"], start_room, start_row, pit_c)[0]
      edge_c = pit_c + 1 if dir_str == "L" else pit_c - 1
      if 0 <= edge_c < 10:
        if k["col"] != edge_c:
          _, walk_reason = self._skill_walk_to(
              edge_c, timeout=min(2.0, timeout), fast=fast
          )
          snap = self._wait_settled(0.12 if fast else 0.25)
          k = snap["kid"]
          if not k["alive"]:
            return "failed", "died"
          if k["room"] != start_room or k["row"] != start_row:
            return "stopped", walk_reason
        land_tid, land_bg = self._tile_at(
            snap["raw"], start_room, start_row, pit_c + delta
        )
        after_tid, _ = self._tile_at(
            snap["raw"], start_room, start_row, pit_c + 2 * delta
        )
        narrow_island = (
            land_tid not in (0, 2, 9, 11)
            and not _is_blocking(land_tid, land_bg)
            and after_tid in (0, 2, 9, 11)
        )
        if narrow_island:
          opp = "R" if dir_str == "L" else "L"
          for _ in range(2):
            kc = self._snap()["kid"]
            x_lip_ni = kc["x"] - (58 + 14 * edge_c)
            if kc["col"] != edge_c or not (
                (dir_str == "L" and 0 <= x_lip_ni < 7)
                or (dir_str == "R" and 6 < x_lip_ni <= 13)
            ):
              break
            self._turn_to(opp)
            self._careful_step(opp, hold_s=0.10)
            self._wait_true_idle(0.35)
        elif pit_tid in (0, 6, 9, 11):
          snap = self._turn_to(dir_str)
          if not fast or snap["kid"]["action"] != 0:
            snap = self._wait_true_idle(0.14 if fast else 0.25)
          rem_s = max(0.6, timeout - (self._total_ticks - t_start) / _HZ)
          for _ in range(_sec_to_ticks(min(1.6, rem_s))):
            snap = self._snap()
            k = snap["kid"]
            if not k["alive"]:
              return "failed", "died"
            if k["room"] != start_room:
              return "stopped", "room_changed"
            if k["row"] != start_row:
              return "stopped", "row_changed"
            if k["col"] != edge_c:
              break
            x_lip = k["x"] - (58 + 14 * edge_c)
            if pit_tid in (6, 11) and not (
                is_two_tile
                or (
                    self._tile_at(
                        snap["raw"], start_room, start_row, pit_c + delta
                    )[0]
                    == 11
                )
            ):
              if (
                  dir_str == "L"
                  and x_lip <= (10 if (fast and pit_tid == 6) else 8)
              ) or (
                  dir_str == "R"
                  and x_lip >= (8 if (fast and pit_tid == 6) else 10)
              ):
                break
            elif (dir_str == "L" and x_lip <= (6 if is_two_tile else 9)) or (
                dir_str == "R" and x_lip >= 17
            ):
              break
            if (pit_c == -1 and dir_str == "L" and k["x"] <= 66) or (
                pit_c == 10 and dir_str == "R" and k["x"] >= 188
            ):
              break
            prev_x = k["x"]
            if self._has_undrunk_potion_near(
                snap["raw"], start_room, start_row, k["col"]
            ):
              x_in_tile = (k["x"] - 58) % 14
              if (dir_str == "R" and x_in_tile >= 11) or (
                  dir_str == "L" and x_in_tile <= 3
              ):
                break
              self._tap_step_no_shift(dir_str, hold_s=0.08)
            else:
              big_gap = fast and (
                  (
                      pit_tid not in (6, 11)
                      and ((dir_str == "L" and x_lip >= 10) or (dir_str == "R" and x_lip <= 8))
                  )
                  or (
                      pit_tid == 6
                      and ((dir_str == "L" and x_lip >= 13) or (dir_str == "R" and x_lip <= 5))
                  )
              )
              self._careful_step(
                  dir_str,
                  hold_s=0.11 if big_gap else 0.08,
                  shift_tail_s=0.20,
                  pre_sleep_s=0.08,
              )
            after_k = self._wait_true_idle(0.35 if fast else 0.55)["kid"]
            if not after_k["alive"]:
              return "failed", "died"
            if after_k["room"] != start_room:
              return "stopped", "room_changed"
            if after_k["row"] != start_row:
              return "stopped", "row_changed"
            if pit_tid in (6, 11) and after_k["col"] != edge_c:
              break
            if (
                after_k["x"] == prev_x
                and after_k["action"] == 0
                and after_k["col"] == edge_c
            ):
              break
        else:
          rem_s = max(0.8, timeout - (self._total_ticks - t_start) / _HZ)
          edge_status, edge_reason = self._skill_step_to_edge(
              dir_str, timeout=min(2.0, rem_s)
          )
          if edge_status == "stopped" and edge_reason in (
              "died",
              "room_changed",
              "row_changed",
          ):
            return (
                ("failed", "died")
                if edge_reason == "died"
                else (edge_status, edge_reason)
            )

    sj_land_tid = (
        self._tile_at(snap["raw"], start_room, start_row, pit_c + delta)[0]
        if pit_c is not None and (-3 <= pit_c + delta <= 12)
        else 1
    )
    sj2_tid, sj2_bg = (
        self._tile_at(snap["raw"], start_room, start_row, pit_c + 2 * delta)
        if pit_c is not None and (-3 <= pit_c + 2 * delta <= 12)
        else (1, 0)
    )
    solid_2tile = (
        is_two_tile
        and sj2_tid not in (0, 2, 9, 11)
        and not _is_blocking(sj2_tid, sj2_bg)
    )
    b_loose_2tile = (
        pit_tid == 6
        and sj_land_tid in (0, 2, 9, 11)
        and sj2_tid not in (0, 2, 9, 11)
        and not _is_blocking(sj2_tid, sj2_bg)
    )
    use_midair_grab = (
        pit_c is not None
        and not narrow_island
        and (pit_tid in (0, 9) or (is_two_tile and not b_loose_2tile))
        and sj_land_tid != 11
        and not solid_2tile
    )
    snap = self._turn_to(dir_str)
    if snap["kid"]["action"] != 0:
      snap = self._wait_true_idle(0.35 if fast else 0.55)
    start_room = snap["kid"]["room"]
    start_row = snap["kid"]["row"]

    # Wait for chomper safe opening if a standing jump can land on a chomper tile.
    land_cols = (
        (
            (pit_c + 2 * delta, pit_c + 3 * delta)
            if is_two_tile
            else (pit_c + delta, pit_c + 2 * delta)
        )
        if pit_c is not None
        else (snap["kid"]["col"] + delta, snap["kid"]["col"] + 2 * delta)
    )
    for lc in land_cols:
      if (
          0 <= lc < 10
          and self._tile_at(snap["raw"], start_room, start_row, lc)[0] == 18
      ):
        snap, _ = self._wait_chomper_safe(start_room, start_row, lc)
        if not snap["kid"]["alive"]:
          return "failed", "died"
        for _ in range(_sec_to_ticks(1.5)):
          tid_lc, bg_lc = self._tile_at(snap["raw"], start_room, start_row, lc)
          if tid_lc != 18 or (10 <= (bg_lc & 0x7F) <= 14):
            break
          self._step_ticks(1)
          snap = self._snap()
          if not snap["kid"]["alive"]:
            return "failed", "died"

    self._set_key("UP", True)
    self._set_key(dir_key, True)
    try:
      self._step_ticks(
          _sec_to_ticks(0.32 if (solid_2tile or b_loose_2tile) else 0.22)
      )
      if use_midair_grab:
        self._set_key("UP", False)
        self._set_key(dir_key, False)
        self._set_key("LEFTSHIFT", True)
        self._midair_grab_and_climb(
            start_room,
            start_row,
            0.76 if fast else 0.85,
            _sec_to_ticks(0.12),
        )
    finally:
      self._release_all()

    if sj_land_tid == 11 and not b_loose_2tile:
      self._wait_settled(0.45)
    elif self._snap()["kid"]["action"] != 0:
      if fast:
        for _ in range(_sec_to_ticks(0.95)):
          self._step_ticks(1)
          jk = self._snap()["kid"]
          if not jk["alive"] or jk["action"] == 0 or jk["frame"] == 31 or jk["row"] != start_row:
            break
      else:
        self._step_ticks(_sec_to_ticks(0.15))
        self._wait_true_idle(0.95)
    final_k = self._snap()["kid"]
    if final_k["alive"] and final_k["row"] > start_row and (
        final_k["action"] in (3, 4, 5) or final_k["fall_y"] != 0
    ):
      final_k = self._wait_settled(0.65)["kid"]
    if not final_k["alive"]:
      return "failed", "died"
    if final_k["room"] != start_room:
      return "ok", "jumped_room_changed"
    if final_k["row"] > start_row:
      return "ok", "jumped_dropped_row"
    return "ok", "jumped"

  def _skill_fight_guard(
      self, max_sec: float = 25.0
  ) -> tuple[str, str, dict[str, Any]]:
    max_ticks = _sec_to_ticks(max_sec)
    t_start = self._total_ticks
    init_snap = self._snap()
    kid_hp_before = init_snap["hitp_curr"]
    guard_hp_before = init_snap["guardhp_curr"]
    init_guard_x = init_snap["guard_full"]["x"]
    init_guard_col = init_snap["guard_full"]["col"]
    cycles = 0
    stale_cycles = 0
    last_guard_hp = guard_hp_before
    pit_behind_triggered = False

    def _build_telemetry(
        snap_now: Mapping[str, Any], defeated: bool
    ) -> dict[str, Any]:
      k_now = snap_now["kid"]
      return {
          "ok": bool(defeated),
          "guard_defeated": bool(defeated),
          "kid_alive": bool(k_now["alive"] and snap_now["hitp_curr"] > 0),
          "kid_hp_before": kid_hp_before,
          "kid_hp_after": snap_now["hitp_curr"],
          "guard_hp_before": guard_hp_before,
          "guard_hp_after": snap_now["guardhp_curr"],
          "cycles": cycles,
          "pit_behind_triggered": pit_behind_triggered,
      }

    def _poll_check(
        snap_now: Mapping[str, Any]
    ) -> tuple[str, str, dict[str, Any]] | None:
      k_now = snap_now["kid"]
      g_now = snap_now["guard_full"]
      is_skel = (
          init_snap["guard_full"].get("charid") == 4
          or g_now.get("charid") == 4
      )
      if not k_now["alive"] or snap_now["hitp_curr"] <= 0:
        # SDLPoP clears hitp_curr 1 tick before setting Kid.alive = 0; advance
        # up to 12 ticks so downstream callers see alive=False cleanly.
        for _ in range(12):
          if not snap_now["kid"]["alive"]:
            break
          self._step_ticks(1)
          snap_now = self._snap()
        return "failed", "kid_died", _build_telemetry(snap_now, False)
      if not g_now["alive"] or (
          snap_now["guardhp_curr"] <= 0 and not is_skel
      ):
        return "ok", "guard_defeated", _build_telemetry(snap_now, True)
      if k_now["room"] != g_now["room"]:
        if is_skel:
          return "ok", "guard_defeated", _build_telemetry(snap_now, True)
        return (
            "stopped",
            "guard_different_room",
            _build_telemetry(snap_now, False),
        )
      if k_now["row"] != g_now["row"]:
        if is_skel:
          return "ok", "guard_defeated", _build_telemetry(snap_now, True)
        return (
            "stopped",
            "guard_different_row",
            _build_telemetry(snap_now, False),
        )
      if snap_now["have_sword"] == 0:
        return "failed", "no_sword", _build_telemetry(snap_now, False)
      return None

    def _sleep_poll(
        dur_s: float,
    ) -> tuple[dict[str, Any], tuple[str, str, dict[str, Any]] | None]:
      ticks = min(
          max(0, max_ticks - (self._total_ticks - t_start)),
          _sec_to_ticks(dur_s),
      )
      for _ in range(ticks):
        self._step_ticks(1)
        snap_now = self._snap()
        res = _poll_check(snap_now)
        if res is not None:
          return snap_now, res
      snap_now = self._snap()
      return snap_now, _poll_check(snap_now)

    def _pulse(
        key: str, hold_s: float, tail_s: float = 0.0
    ) -> tuple[dict[str, Any], tuple[str, str, dict[str, Any]] | None]:
      self._set_key(key, True)
      snap_now, res_now = _sleep_poll(hold_s)
      self._set_key(key, False)
      if res_now is not None:
        return snap_now, res_now
      if tail_s > 0.0:
        return _sleep_poll(tail_s)
      return snap_now, None

    def _hazard_info(
        snap_now: Mapping[str, Any], k_now: Mapping[str, Any], guard_dir: str
    ) -> tuple[bool, bool, bool]:
      k_col = k_now["col"]
      if not (0 <= k_col < 10):
        k_col = min(9, max(0, (k_now["x"] - 58) // 14))
      fwd_step = -1 if guard_dir == "L" else 1
      front_tid, front_bg = self._tile_at(
          snap_now["raw"], k_now["room"], k_now["row"], k_col + fwd_step
      )
      behind_tid, _ = self._tile_at(
          snap_now["raw"], k_now["room"], k_now["row"], k_col - fwd_step
      )
      front_haz = (
          front_tid == 18
          or self._is_walk_hazard(
              snap_now["raw"],
              k_now["room"],
              k_now["row"],
              k_col + fwd_step,
              front_tid,
          )
          or _is_blocking(front_tid, front_bg)
      )
      x_in_tile = (k_now["x"] - 58) % 14
      at_front_edge = front_tid == 18 or (guard_dir == "L" and x_in_tile <= 5) or (
          guard_dir == "R" and x_in_tile >= 9
      )
      pit_behind = behind_tid in (0, 2, 9, 11)
      return front_haz, at_front_edge, pit_behind

    try:
      while self._total_ticks - t_start < max_ticks:
        snap = self._snap()
        res = _poll_check(snap)
        if res is not None:
          return res

        k = snap["kid"]
        g = snap["guard_full"]
        guard_dir = "L" if g["x"] < k["x"] else "R"
        fwd_key = "RIGHT" if guard_dir == "R" else "LEFT"
        dx = abs(g["x"] - k["x"])
        front_haz, at_front_edge, pit_behind = _hazard_info(snap, k, guard_dir)
        if pit_behind:
          pit_behind_triggered = True

        if k["sword"] == 2 and k["dir"] != guard_dir and dx > 28:
          snap, res = _pulse("DOWN", 0.10, 0.25)
          if res is not None:
            return res
          k = snap["kid"]
          g = snap["guard_full"]
          guard_dir = "L" if g["x"] < k["x"] else "R"
          fwd_key = "RIGHT" if guard_dir == "R" else "LEFT"
          dx = abs(g["x"] - k["x"])

        if k["sword"] == 0 and k["dir"] != guard_dir:
          self._turn_to(guard_dir)
          snap, res = _sleep_poll(0.08)
          if res is not None:
            return res
          k = snap["kid"]
          g = snap["guard_full"]
          guard_dir = "L" if g["x"] < k["x"] else "R"
          fwd_key = "RIGHT" if guard_dir == "R" else "LEFT"
          dx = abs(g["x"] - k["x"])
          front_haz, at_front_edge, pit_behind = _hazard_info(
              snap, k, guard_dir
          )

        def _parry_active_strike(
            s_cur: dict[str, Any] | None = None,
        ) -> tuple[dict[str, Any], tuple[str, str, dict[str, Any]] | None]:
          s_now = snap if s_cur is None else s_cur
          if s_now["guard_full"]["frame"] not in (151, 152, 153, 162, 168):
            return s_now, None
          self._set_key("UP", True)
          try:
            for _ in range(_sec_to_ticks(0.50)):
              s_now, res_now = _sleep_poll(0.08)
              if res_now is not None:
                return s_now, res_now
              gf_now = s_now["guard_full"]["frame"]
              if gf_now not in (151, 152, 153, 162, 168) or s_now["kid"]["frame"] == 161:
                break
          finally:
            self._set_key("UP", False)
          return s_now, None

        def _parry_and_strike(
            parry_hold_s: float,
        ) -> tuple[dict[str, Any], tuple[str, str, dict[str, Any]] | None]:
          was_striking = snap["guard_full"]["frame"] in (151, 152, 153, 162, 168)
          s_now, res_now = _parry_active_strike()
          if res_now is not None:
            return s_now, res_now
          if not was_striking and s_now["kid"]["frame"] != 161:
            s_now, res_now = _pulse("UP", parry_hold_s, 0.0)
            if res_now is not None:
              return s_now, res_now
            s_now, res_now = _parry_active_strike(s_now)
            if res_now is not None:
              return s_now, res_now
          s_now, res_now = _pulse("LEFTSHIFT", 0.10, 0.0)
          if res_now is not None:
            return s_now, res_now
          for _ in range(_sec_to_ticks(0.18)):
            s_now, res_now = _sleep_poll(0.08)
            if res_now is not None:
              return s_now, res_now
            if s_now["guard_full"]["frame"] in (151, 152, 153, 162, 168):
              return _parry_active_strike(s_now)
          return s_now, None

        cycles += 1
        is_skel = g.get("charid") == 4
        if k["sword"] != 2:
          if dx > 34 or (dx > 28 and g["frame"] == 171):
            if front_haz and at_front_edge:
              return "stopped", "pit_in_front", _build_telemetry(snap, False)
            self._set_key(fwd_key, True)
            try:
              for _ in range(_sec_to_ticks(0.16)):
                self._step_ticks(1)
                snap = self._snap()
                res = _poll_check(snap)
                if res is not None:
                  return res
                k_now = snap["kid"]
                g_now = snap["guard_full"]
                if k_now["sword"] == 2 or g_now["frame"] != 171 or abs(g_now["x"] - k_now["x"]) <= 34:
                  break
                fh, afe, _ = _hazard_info(
                    snap,
                    k_now,
                    "L" if g_now["x"] < k_now["x"] else "R",
                )
                if fh and afe:
                  break
            finally:
              self._set_key(fwd_key, False)
            snap, res = _sleep_poll(0.16)
            if res is not None:
              return res
            if snap["kid"]["sword"] == 2:
              continue
          if snap["kid"]["action"] != 0:
            self._release_all()
            snap = self._wait_true_idle(0.35)
            res = _poll_check(snap)
            if res is not None:
              return res
          kn_d = snap["kid"]
          gn_d = snap["guard_full"]
          gd_d = "L" if gn_d["x"] < kn_d["x"] else "R"
          fh_d, afe_d, pb_d = _hazard_info(snap, kn_d, gd_d)
          x_tile_d = (kn_d["x"] - 58) % 14
          if (
              pb_d
              and not (fh_d and afe_d)
              and abs(gn_d["x"] - kn_d["x"]) > 16
              and ((gd_d == "L" and x_tile_d >= 7) or (gd_d == "R" and x_tile_d <= 7))
          ):
            step_hold = 0.09 if abs(gn_d["x"] - kn_d["x"]) <= 24 else 0.14
            snap, res = _pulse("RIGHT" if gd_d == "R" else "LEFT", step_hold, 0.08)
            if res is not None:
              return res
            if snap["kid"]["sword"] == 2:
              continue
          snap, res = _pulse("LEFTSHIFT", 0.12, 0.10)
          if res is not None:
            return res
          continue

        if dx > 34:
          if front_haz and at_front_edge:
            return "stopped", "pit_in_front", _build_telemetry(snap, False)
          self._set_key(fwd_key, True)
          try:
            for _ in range(_sec_to_ticks(0.16)):
              self._step_ticks(1)
              snap = self._snap()
              res = _poll_check(snap)
              if res is not None:
                return res
              k_now = snap["kid"]
              g_now = snap["guard_full"]
              if abs(g_now["x"] - k_now["x"]) <= 28:
                break
              fh, afe, _ = _hazard_info(
                  snap,
                  k_now,
                  "L" if g_now["x"] < k_now["x"] else "R",
              )
              if fh and afe:
                break
          finally:
            self._set_key(fwd_key, False)
          snap, res = _sleep_poll(0.08)
          if res is not None:
            return res
          continue

        if snap["guardhp_curr"] < last_guard_hp:
          last_guard_hp = snap["guardhp_curr"]
          stale_cycles = 0
        else:
          stale_cycles += 1

        can_step_fwd = (not (front_haz and at_front_edge)) and k["dir"] == guard_dir
        if dx >= (18 if pit_behind else 14) and can_step_fwd:
          for _ in range(_sec_to_ticks(0.35)):
            if snap["kid"]["frame"] not in (151, 152, 153, 154, 155, 156, 157):
              break
            snap, res = _sleep_poll(0.08)
            if res is not None:
              return res
          snap, res = _parry_active_strike()
          if res is not None:
            return res
          if snap["guard_full"]["frame"] not in (151, 152, 153, 162, 168):
            snap, res = _pulse(fwd_key, 0.09 if dx <= 24 else 0.14, 0.08)
            if res is not None:
              return res
          continue

        if (
            stale_cycles >= (2 if is_skel else 3)
            and dx >= 10
            and can_step_fwd
        ):
          for _ in range(_sec_to_ticks(0.35)):
            if snap["kid"]["frame"] not in (151, 152, 153, 154, 155, 156, 157):
              break
            snap, res = _sleep_poll(0.08)
            if res is not None:
              return res
          snap, res = _parry_active_strike()
          if res is not None:
            return res
          snap, res = _pulse(fwd_key, 0.14, 0.08)
          if res is not None:
            return res
          snap, res = _parry_and_strike(0.12)
          if res is not None:
            return res
          stale_cycles = 0
          last_guard_hp = min(last_guard_hp, snap["guardhp_curr"])
          continue

        x_in_now = (k["x"] - 58) % 14
        near_pit_behind = pit_behind and (
            (guard_dir == "L" and x_in_now >= 6)
            or (guard_dir == "R" and x_in_now <= 7)
        )
        if pit_behind and (dx > 11 or (near_pit_behind and dx >= 8)) and can_step_fwd:
          snap, res = _pulse(fwd_key, 0.12, 0.08)
          if res is not None:
            return res

        if is_skel and cycles % 3 == 0 and dx <= 12:
          snap, res = _pulse("LEFTSHIFT", 0.10, 0.24)
          if res is not None:
            return res
        else:
          snap, res = _parry_and_strike(0.16)
          if res is not None:
            return res

      final_snap = self._snap()
      res = _poll_check(final_snap)
      if res is not None:
        return res
      gf_end = final_snap["guard_full"]
      if (
          gf_end["x"] != init_guard_x
          or gf_end["col"] != init_guard_col
          or final_snap["guardhp_curr"] < guard_hp_before
      ):
        return "ok", "guard_pushed", _build_telemetry(final_snap, False)
      return "timeout", "timeout", _build_telemetry(final_snap, False)
    finally:
      self._release_all()

  def _skill_drink_potion(
      self, target_col: int, timeout: float = 5.0
  ) -> tuple[str, str]:
    if not (0 <= target_col < 10):
      raise ValueError("col must be between 0 and 9")
    snap = self._sheathe_if_drawn()
    k = snap["kid"]
    start_room = k["room"]
    start_row = k["row"]
    tid, bg = self._tile_at(snap["raw"], start_room, start_row, target_col)
    if tid != 10 or (bg >> 3) not in (1, 2, 3):
      return "skipped", "not_beneficial"

    align_col = target_col
    face_dir = None
    if k["col"] != target_col:
      lo_c, hi_c = (1, 8) if 1 <= target_col <= 8 else (0, 9)
      cands = sorted(
          ((target_col - 1, "R"), (target_col + 1, "L")),
          key=lambda x: abs(x[0] - k["col"]),
      )
      for cand_c, fdir in cands:
        if lo_c <= cand_c <= hi_c:
          ct, cbg = self._tile_at(snap["raw"], start_room, start_row, cand_c)
          if not self._is_walk_hazard(
              snap["raw"], start_room, start_row, cand_c, ct
          ) and not _is_blocking(ct, cbg):
            align_col = cand_c
            face_dir = fdir
            break

    if k["col"] != align_col:
      _, rsn_w = self._skill_walk_to(align_col, timeout=min(float(timeout), 3.0))
      snap = self._wait_true_idle(0.45)
      k = snap["kid"]
      if not k["alive"]:
        return "failed", "died"
      if k["room"] != start_room or k["row"] != start_row:
        return "stopped", rsn_w

    def _attempt_drink() -> str:
      snap_d = self._snap()
      tid_now, bg_now = self._tile_at(
          snap_d["raw"], start_room, start_row, target_col
      )
      if tid_now != 10 or (bg_now >> 3) not in (1, 2, 3):
        return "already"
      if face_dir is not None and snap_d["kid"]["col"] != target_col:
        self._turn_to(face_dir)
        self._wait_true_idle(0.40)
      hp0, hpm0 = snap_d["hitp_curr"], snap_d["hitp_max"]
      ff0 = int(snap_d.get("is_feather_fall", 0) or 0)
      self._set_key("LEFTSHIFT", True)
      self._step_ticks(_sec_to_ticks(0.15))
      self._set_key("LEFTSHIFT", False)
      for _ in range(_sec_to_ticks(3.0)):
        self._step_ticks(1)
        s_now = self._snap()
        tn, bn = self._tile_at(
            s_now["raw"], start_room, start_row, target_col
        )
        if (
            tn != 10
            or (bn >> 3) == 0
            or s_now["hitp_curr"] > hp0
            or s_now["hitp_max"] > hpm0
            or int(s_now.get("is_feather_fall", 0) or 0) > ff0
        ):
          self._wait_true_idle(2.2)
          return "drunk"
        if not s_now["kid"]["alive"]:
          return "died"
      return "missed"

    res1 = _attempt_drink()
    if res1 in ("drunk", "already"):
      return "ok", "drunk"
    if res1 == "died":
      return "failed", "died"

    for _ in range(4):
      k_r = self._snap()["kid"]
      if (
          k_r["room"] != start_room
          or k_r["row"] != start_row
          or k_r["col"] == target_col
      ):
        break
      sdir = "R" if target_col > k_r["col"] else "L"
      self._turn_to(sdir)
      self._tap_step_no_shift(sdir, hold_s=0.08)
      self._wait_true_idle(0.35)
    if self._snap()["kid"]["room"] == start_room:
      res2 = _attempt_drink()
    else:
      res2 = "missed"
    if res2 in ("drunk", "already"):
      return "ok", "drunk"
    if res2 == "died":
      return "failed", "died"
    return "failed", "not_drunk"

  def _skill_pickup(
      self, col: int | None = None, timeout: float = 3.5
  ) -> tuple[str, str]:
    snap = self._sheathe_if_drawn()
    if col is not None and snap["kid"]["col"] != col:
      st_w, rsn_w = self._skill_walk_to(col, timeout=min(timeout, 2.5))
      snap = self._wait_true_idle(0.35)
      if not snap["kid"]["alive"]:
        return "failed", "died"
      if st_w == "stopped" and rsn_w in ("room_changed", "row_changed"):
        return "stopped", rsn_w
    sw0 = snap["have_sword"]
    hp0 = snap["hitp_curr"]
    hpm0 = snap["hitp_max"]
    self._set_key("LEFTSHIFT", True)
    self._step_ticks(_sec_to_ticks(0.16))
    self._set_key("LEFTSHIFT", False)
    self._wait_true_idle(2.0)
    after = self._snap()
    if not after["kid"]["alive"]:
      return "failed", "died"
    if after["have_sword"] > sw0:
      return "ok", "picked_up_sword"
    if after["hitp_curr"] > hp0 or after["hitp_max"] > hpm0:
      return "ok", "drunk_potion"
    return "ok", "picked_up"

  def _skill_enter_exit_door(
      self, col: int | None = None, timeout: float = 5.0
  ) -> tuple[str, str]:
    snap = self._sheathe_if_drawn()
    start_level = snap["level"]
    if col is not None and snap["kid"]["col"] != col:
      st_w, rsn_w = self._skill_walk_to(col, timeout=min(timeout, 3.0))
      snap = self._wait_true_idle(0.35)
      if not snap["kid"]["alive"]:
        return "failed", "died"
      if st_w not in ("ok", "reached") and abs(snap["kid"]["col"] - col) > 1:
        return st_w, rsn_w
    self._set_key("UP", True)
    self._step_ticks(_sec_to_ticks(0.25))
    self._set_key("UP", False)
    for _ in range(_sec_to_ticks(timeout)):
      self._step_ticks(1)
      now = self._snap()
      if not now["kid"]["alive"]:
        return "failed", "died"
      if now["level"] > start_level or self._env.level_completed:
        return "ok", "entered_exit_door"
    return "ok", "entered_exit_door"

  def _skill_blind_sprint(
      self, dir_str: str, max_sec: float = 20.0
  ) -> tuple[str, str]:
    delta = 1 if dir_str == "R" else -1
    dir_key = "RIGHT" if dir_str == "R" else "LEFT"
    max_ticks = _sec_to_ticks(max_sec)
    self._sheathe_if_drawn()
    snap = self._turn_to(dir_str)
    k = snap["kid"]
    if not k["alive"]:
      return "failed", "died"
    start_row = k["row"]
    last_x = k["x"]
    last_rm = k["room"]
    last_move_tick = self._total_ticks
    jump_cd_tick = 0
    chomp_cd_tick = 0
    saw_open_gate = False

    self._set_key(dir_key, True)
    try:
      for _ in range(max_ticks):
        self._step_ticks(1)
        snap = self._snap()
        k = snap["kid"]
        raw = snap["raw"]
        now_tick = self._total_ticks
        if not k["alive"]:
          return "failed", "died"
        if k["row"] != start_row and (
            k["action"] == 0 or k["row"] >= start_row + 2 or k["action"] == 4
        ):
          self._set_key(dir_key, False)
          if k["action"] in (3, 4) or k["fall_y"] != 0:
            self._wait_settled(0.65)
          if not self._snap()["kid"]["alive"]:
            return "failed", "died"
          return "ok", "dropped_row"

        g = snap["guard_full"]
        if (
            g["alive"]
            and snap["guardhp_curr"] > 0
            and g["room"] == k["room"]
            and g["row"] == k["row"]
            and (
                (dir_str == "R" and -8 <= g["x"] - k["x"] <= 95)
                or (dir_str == "L" and -8 <= k["x"] - g["x"] <= 95)
            )
        ):
          self._set_key(dir_key, False)
          self._wait_true_idle(0.25)
          return "stopped", "guard_ahead"

        cur_t, cur_bg = self._tile_at(raw, k["room"], k["row"], k["col"])
        prev_t, prev_bg = self._tile_at(
            raw, k["room"], k["row"], k["col"] - delta
        )
        if (cur_t == 4 and cur_bg > 0) or (prev_t == 4 and prev_bg > 0):
          saw_open_gate = True
        if (
            saw_open_gate
            and prev_t == 4
            and prev_bg > 0
            and cur_t not in (0, 2, 4, 9, 11)
        ):
          self._set_key(dir_key, False)
          self._wait_true_idle(0.25)
          return "ok", "passed_gate"
        if cur_t in (16, 17) and cur_bg > 0:
          self._set_key(dir_key, False)
          self._wait_true_idle(0.25)
          return "ok", "passed_gate"

        if k["x"] != last_x or k["room"] != last_rm:
          last_x = k["x"]
          last_rm = k["room"]
          last_move_tick = now_tick
        elif now_tick - last_move_tick >= _sec_to_ticks(0.55):
          return "stopped", "wall_or_closed_gate"

        if k["action"] == 1 and 1 <= k["frame"] <= 15 and now_tick >= jump_cd_tick:
          for d in (1, 2, 3):
            c = k["col"] + d * delta
            tid, bg = self._tile_at(raw, k["room"], start_row, c)
            if _is_blocking(tid, bg):
              break
            if tid == 18:
              if d <= 2 and now_tick >= chomp_cd_tick:
                self._set_key(dir_key, False)
                self._wait_true_idle(0.45)
                self._wait_chomper_safe(k["room"], start_row, c)
                self._set_key(dir_key, True)
                chomp_cd_tick = self._total_ticks + _sec_to_ticks(1.1)
                last_move_tick = self._total_ticks
              break
            if tid in (0, 2, 9, 11):
              if tid == 11 and all(
                  0 <= c + kp * delta < 10
                  and self._tile_at(raw, k["room"], start_row, c + kp * delta)[0]
                  in (0, 9, 11)
                  for kp in (1, 2, 3, 4)
              ):
                continue
              edge_col = c - delta
              pit_w = 0
              for pw in range(1, 6):
                pt_w, _ = self._tile_at(
                    raw, k["room"], start_row, edge_col + pw * delta
                )
                if pt_w in (0, 2, 9, 11):
                  pit_w += 1
                else:
                  break
              lip_x = (
                  (58 + edge_col * 14)
                  if dir_str == "L"
                  else (58 + (edge_col + 1) * 14)
              )
              dist_px = (k["x"] - lip_x) if dir_str == "L" else (lip_x - k["x"])
              land_c = edge_col + (pit_w + 1) * delta
              land_tid, land_bg = self._tile_at(
                  raw, k["room"], start_row, land_c
              )
              timed_gate_jump = (
                  pit_w == 4 and land_tid == 4 and land_bg >= 32
              )
              if pit_w >= 5 or (pit_w == 4 and not timed_gate_jump):
                self._set_key(dir_key, False)
                self._wait_true_idle(0.35)
                return "stopped", "pit_edge"
              if pit_w >= 4:
                trig = (dist_px <= 27 and k["frame"] >= 6) or dist_px <= 4
              elif pit_w == 3:
                trig = (dist_px <= 31 and 7 <= k["frame"] <= 14) or dist_px <= 4
              else:
                trig = (dist_px <= 25 and k["frame"] >= 6) or dist_px <= 4
              if trig:
                jump_rm = k["room"]
                self._set_key("UP", True)
                jk = k
                for _ in range(_sec_to_ticks(0.36)):
                  self._step_ticks(1)
                  jk = self._snap()["kid"]
                  if not jk["alive"] or jk["frame"] >= 34 or jk["action"] != 1:
                    break
                if not jk["alive"]:
                  return "failed", "died"
                if pit_w >= 4:
                  for _ in range(_sec_to_ticks(0.38)):
                    if (
                        jk["frame"] >= 39
                        or jk["action"] != 1
                        or not jk["alive"]
                    ):
                      break
                    self._step_ticks(1)
                    jk = self._snap()["kid"]
                  self._set_key("UP", False)
                  self._set_key(dir_key, False)
                  self._set_key("LEFTSHIFT", True)
                  self._midair_grab_and_climb(
                      jump_rm, start_row, 1.35, _sec_to_ticks(0.35)
                  )
                  self._set_key("LEFTSHIFT", False)
                  ck = self._snap()["kid"]
                  if not ck["alive"]:
                    return "failed", "died"
                  if ck["row"] > start_row:
                    return "ok", "dropped_row"
                  self._set_key(dir_key, True)
                  last_x = ck["x"]
                  last_rm = ck["room"]
                  last_move_tick = self._total_ticks
                  jump_cd_tick = last_move_tick + _sec_to_ticks(0.30)
                else:
                  self._set_key("UP", False)
                  started_jump = jk["frame"] >= 34
                  for _ in range(_sec_to_ticks(1.25)):
                    self._step_ticks(1)
                    lk = self._snap()["kid"]
                    if not lk["alive"]:
                      return "failed", "died"
                    if lk["row"] > start_row and (
                        lk["action"] == 0
                        or lk["row"] >= start_row + 2
                        or lk["action"] == 4
                    ):
                      self._set_key(dir_key, False)
                      if lk["action"] in (3, 4) or lk["fall_y"] != 0:
                        self._wait_settled(0.65)
                      if not self._snap()["kid"]["alive"]:
                        return "failed", "died"
                      return "ok", "dropped_row"
                    if lk["frame"] >= 34:
                      started_jump = True
                    if started_jump and (
                        (lk["action"] == 1 and 1 <= lk["frame"] <= 15)
                        or lk["action"] == 0
                    ):
                      break
                  lk = self._snap()["kid"]
                  last_x = lk["x"]
                  last_rm = lk["room"]
                  last_move_tick = self._total_ticks
                  jump_cd_tick = last_move_tick + _sec_to_ticks(0.25)
              break
    finally:
      self._release_all()
    return "timeout", "timeout"
