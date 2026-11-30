"""High-level Gemini strategist and dynamic explored-room graph for Two-Speed Hybrid."""

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import time
from typing import Any

from absl import logging
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from google.genai import types

from pop_agent.world_map import visible_vertical_links

_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-3.6-flash",
)
_STRATEGIST_SYSTEM = (
    "You are the high-level strategist for an autonomous Prince of Persia agent. "
    "Output ONLY ONE crisp tactical sentence (<=35 words) as the immediate subgoal "
    "for the fast action executor. Rules: "
    "(1) If have_sword=0, NEVER enter or fight in guard_rooms; follow unexplored "
    "frontier_exits or known_targets to find sword (S) and use pickup_sword when visible. "
    "(2) Use standing_jump_L/R over 1-tile spike/pit gaps and running_jump_L/R over wider gaps. "
    "(3) If have_sword=1, defeat blocking guards, use press_button on visible B/b tiles "
    "to open closed exit_doors/gates, and finally enter_exit_door. "
    "(4) Room links may be on another row: if cross_room_L/R or wall/edge stalls, "
    "try climb_ledge_L/R, safe_hang_drop_L/R, or move toward another frontier exit."
)


def percentile(values: Sequence[float], pct: float) -> float:
  """Computes linear-interpolated percentile for a sequence of floats."""
  if not values:
    return 0.0
  ordered = sorted(values)
  idx = (len(ordered) - 1) * (pct / 100.0)
  lo, hi = int(idx), min(int(idx) + 1, len(ordered) - 1)
  return ordered[lo] * (1.0 - (idx - lo)) + ordered[hi] * (idx - lo)


def is_noop_step(
    cur_pos: tuple[int, int, int], post_pos: tuple[int, int, int],
    pre_x: int, post_x: int, status: str,
) -> bool:
  """Returns True if an action produced no meaningful movement or hit a wall/edge."""
  status_lower = status.lower()
  if status.startswith("cross_room_") and post_pos[0] == cur_pos[0]:
    return True
  if status_lower.startswith("failed:") and status_lower != "failed:died":
    return True
  if any(t in status_lower for t in ("climbed=false", "max_retries", "wall_blocked", "did_not_drop")):
    return True
  if post_pos[0] != cur_pos[0] or post_pos[1] != cur_pos[1] or abs(post_x - pre_x) >= 6:
    return False
  if "timeout" in status_lower:
    return True
  return abs(post_x - pre_x) <= 4


def _find_tiles(state: Mapping[str, Any], chars: str) -> list[tuple[int, int]]:
  """Returns ``(row, col)`` positions of ``chars`` within ``state['grid']``."""
  return [
      (r, c)
      for r, row_str in enumerate(state.get("grid", []))
      for c, ch in enumerate(row_str)
      if ch in chars
  ]


def unarmed_guard_flee(
    state: Mapping[str, Any], action_options: Sequence[str]
) -> tuple[str, set[str]] | None:
  """Returns ``(flee_action, masked_toward)`` if unarmed on same (room, row) as guard."""
  kid, guard = state.get("kid", {}), state.get("guard", {})
  if state.get("have_sword") or not guard.get("alive"):
    return None
  if guard.get("room") != state.get("drawn_room") or guard.get("row") != kid.get("row"):
    return None
  flee_dir = "L" if int(guard.get("x", 0)) >= int(kid.get("x", 0)) else "R"
  toward_dir = "R" if flee_dir == "L" else "L"
  flee_walk = "walk_left" if flee_dir == "L" else "walk_right"
  toward_walk = "walk_right" if flee_dir == "L" else "walk_left"
  masked = {"fight_guard", "enter_exit_door", toward_walk} | {
      a for a in action_options if a.endswith(f"_{toward_dir}")
  }
  return flee_walk, masked


class ExploredMap:
  """Tracks rooms, exits, hazards, and items discovered purely from live state."""

  def __init__(self) -> None:
    self._rooms: dict[int, dict[str, Any]] = {}

  @property
  def guard_rooms(self) -> list[int]:
    """Returns sorted room IDs where an alive guard has been observed."""
    return sorted(
        rm for rm, info in self._rooms.items() if info.get("guard_alive")
    )

  def update(self, state: Mapping[str, Any], died: bool = False) -> None:
    """Records observations for the current room from live ``/state`` telemetry."""
    room = int(state.get("drawn_room", 0))
    if room <= 0:
      return
    links = state.get("room_links", {})
    up_link, down_link = visible_vertical_links(state)
    entry = self._rooms.setdefault(room, {"deaths": 0, "unarmed_deaths": 0})
    entry["links"] = {
        "L": int(links.get("left", 0) or 0),
        "R": int(links.get("right", 0) or 0),
        "U": up_link,
        "D": down_link,
    }
    entry["swords"] = [] if state.get("have_sword") else _find_tiles(state, "S")
    entry["buttons"] = _find_tiles(state, "Bb")
    entry["exit_doors"] = [
        (int(g["row"]), int(g["col"]), bool(g.get("is_open")))
        for g in state.get("gates", [])
        if g.get("type") == "exit_door"
    ]
    guard = state.get("guard", {})
    if int(guard.get("room", 0) or 0) == room:
      entry["guard_alive"] = bool(guard.get("alive", False))
      entry["guard_rc"] = (guard.get("row"), guard.get("col"))
    if died:
      entry["deaths"] += 1
      if not state.get("have_sword"):
        entry["unarmed_deaths"] += 1

  def format_summary(
      self, state: Mapping[str, Any], history: Sequence[tuple[Any, ...]]
  ) -> str:
    """Formats the explored room graph and recent outcomes for the strategist."""
    visited = set(self._rooms)
    room_lines = []
    for rm in sorted(self._rooms):
      info = self._rooms[rm]
      links = [
          f"{d}->{dst}({'seen' if dst in visited else 'UNVISITED'})"
          for d, dst in info["links"].items()
          if dst > 0
      ]
      tags = []
      if info.get("guard_alive"):
        tags.append(f"GUARD_ALIVE@{info.get('guard_rc')}")
      if info["swords"]:
        tags.append(f"SWORD@{info['swords']}")
      if info["buttons"]:
        tags.append(f"BTN@{info['buttons']}")
      if info["exit_doors"]:
        tags.append(f"EXIT@{info['exit_doors']}")
      if info["deaths"]:
        tags.append(f"deaths={info['deaths']}(unarmed={info['unarmed_deaths']})")
      room_lines.append(
          f"rm{rm}: links=[{', '.join(links) or 'none'}] {' '.join(tags)}"
      )
    kid = state.get("kid", {})
    overlay = "\n".join(
        f"r{i}:{r}" for i, r in enumerate(state.get("grid_overlay", []))
    )
    hist = "; ".join(
        f"rm{h[0]} c{h[1]}r{h[2]}:{h[3]}->{h[4]}" for h in history[-6:]
    )
    guard_alert = ""
    if not state.get("have_sword") and self.guard_rooms:
      rooms_str = ", ".join(str(r) for r in self.guard_rooms)
      guard_alert = (
          f"guard_rooms=[{rooms_str}] — do NOT enter Room {rooms_str} "
          "until have_sword == 1; explore LEFT / UP to find the Sword!\n"
      )
    return (
        f"{guard_alert}"
        f"current: rm={state.get('drawn_room')} c={kid.get('col')} r={kid.get('row')} "
        f"dir={kid.get('dir')} hp={state.get('hitp_curr')} have_sword={state.get('have_sword')}\n"
        f"explored_rooms:\n" + ("\n".join(room_lines) or "none") + "\n"
        f"current_grid:\n{overlay}\nrecent_history: {hist or 'none'}"
    )


def _instant_frontier_hint(frontier_summary: str) -> str:
  """Extracts a concise tactical fallback hint from ``FogOfWarMap`` summary."""
  parts: list[str] = []
  for line in frontier_summary.splitlines():
    if line.startswith(("known_targets:", "frontier_exits:", "STALL_WARNING:")):
      val = line.split(":", 1)[1].strip()
      if val and val != "none":
        parts.append(line.strip())
  if parts:
    return " | ".join(parts)[:180]
  return "Avoid stalled row edges; try opposite direction or change rows."


class StrategistPlanner:
  """Low-frequency Gemini strategist producing subgoals for ``DecisionsPolicy``."""

  def __init__(
      self,
      client: Any | None = None,
      model: str = "gemini-3.1-flash-lite",
      api_key: str | None = None,
      min_interval_s: float = 8.0,
  ) -> None:
    """Initializes the strategist with a GenAI client or ``GEMINI_API_KEY``."""
    self._model = model
    self._min_interval_s = float(min_interval_s)
    self._last_llm_call_t: float | None = None
    self._seen_rooms: set[int] = set()
    if client is not None:
      self._client = client
      return
    env_file = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(dotenv_path=env_file if env_file.is_file() else None)
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key:
      raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")
    self._client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            api_version="v1beta",
            timeout=15_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

  @property
  def model(self) -> str:
    """Returns the active strategist model identifier."""
    return self._model

  def should_replan(
      self,
      turn: int,
      state: Mapping[str, Any],
      prev_room: int | None,
      prev_sword: int | None,
      died: bool,
      history: Sequence[tuple[Any, ...]],
      last_plan_turn: int,
      turns_in_room: int = 0,
      gate_changed: bool = False,
  ) -> bool:
    """Returns True on room/sword/gate change, death, room stall (>=6t), or stuck."""
    room = int(state.get("drawn_room", 0))
    sword = int(state.get("have_sword", 0))
    if last_plan_turn <= 0 or died or room != prev_room or sword != prev_sword or gate_changed:
      return True
    since_plan = turn - last_plan_turn
    if since_plan >= 6 or (turns_in_room >= 6 and since_plan >= 3):
      return True
    if since_plan >= 3 and len(history) >= 2:
      a, b = history[-2], history[-1]
      if (a[0], a[1], a[2]) == (b[0], b[1], b[2]):
        return True
      if all(
          str(x[4]).startswith(("timeout:", "failed:", "stopped:wall_hit"))
          for x in (a, b)
      ):
        return True
    return False

  def plan(
      self,
      state: Mapping[str, Any],
      explored_map: ExploredMap,
      history: Sequence[tuple[Any, ...]],
      frontier_summary: str = "",
  ) -> tuple[str, float]:
    """Queries the strategist model (falling back on 404/429/503) for a subgoal."""
    room = int(state.get("drawn_room", 0) or 0)
    is_new_room = room > 0 and room not in self._seen_rooms
    if room > 0:
      self._seen_rooms.add(room)
    now = time.monotonic()
    if (
        not is_new_room
        and self._last_llm_call_t is not None
        and (now - self._last_llm_call_t) < self._min_interval_s
    ):
      logging.debug(
          "Strategist cooldown active (%.1fs < %.1fs); using frontier hint.",
          now - self._last_llm_call_t,
          self._min_interval_s,
      )
      return _instant_frontier_hint(frontier_summary), 0.0
    self._last_llm_call_t = now
    map_text = explored_map.format_summary(state, history)
    frontier_block = f"{frontier_summary}\n\n" if frontier_summary else ""
    prompt = f"{_STRATEGIST_SYSTEM}\n\n{frontier_block}{map_text}"
    config = types.GenerateContentConfig(
        temperature=0.2,
        max_output_tokens=100,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    candidates = [self._model] + [m for m in _FALLBACK_MODELS if m != self._model]
    for idx, candidate in enumerate(candidates):
      t0 = time.monotonic()
      try:
        response = self._client.models.generate_content(
            model=candidate, contents=prompt, config=config
        )
        t1 = time.monotonic()
        latency_ms = (t1 - t0) * 1000.0
        self._last_llm_call_t = t1
        self._model = candidate
        text = (getattr(response, "text", None) or "").strip()
        subgoal = " ".join(text.splitlines()).strip() or _instant_frontier_hint(frontier_summary)
        return subgoal, latency_ms
      except errors.APIError as exc:
        if getattr(exc, "code", None) not in (400, 404, 429, 500, 503, 504):
          raise
        next_name = candidates[idx + 1] if idx + 1 < len(candidates) else "fog_of_war-hint"
        logging.warning(
            "Strategist model %s returned HTTP %s; falling back to %s.",
            candidate, getattr(exc, "code", None), next_name,
        )
      except Exception as exc:  # pylint: disable=broad-except
        logging.warning("Strategist call %s failed (%s); trying next.", candidate, exc)
    return _instant_frontier_hint(frontier_summary), 0.0
