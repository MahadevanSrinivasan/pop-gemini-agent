"""Antigravity Python SDK strategist and offline known-map benchmark."""

import asyncio
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
from dotenv import load_dotenv
from google.antigravity import Agent
from google.antigravity import AgentBehavior
from google.antigravity import CapabilitiesConfig
from google.antigravity import LocalAgentConfig

from pop_agent.simple_agent import SimpleFogMap

_DIRS = ("left", "right", "up", "down")
_DEFAULT_MODEL = "gemini-3.5-flash-lite"
_SYSTEM_INSTRUCTIONS = (
    "You are the read-only strategic planner for an autonomous Prince of Persia "
    "agent operating on a discovered room graph. Rules:\n"
    "1) Never invent rooms or exits not listed in the discovered map.\n"
    "2) Avoid [DEAD_END] rooms; if have_sword=0 avoid GUARD_ALIVE and go to SWORD.\n"
    "3) If have_sword=1 and a room has GUARD_ALIVE, FIGHT_GUARD to clear it.\n"
    "4) Exit doors start closed: reach BTN and PRESS_BUTTON before TARGET_EXIT_DOOR.\n"
    "5) Follow shortest discovered paths without looping; reply with valid JSON only."
)


@dataclass(frozen=True)
class GoalDecision:
  """Result from a single stateful ``choose_next_goal`` query."""

  goal: str
  reasoning: str
  latency_ms: float
  used_fallback: bool = False


def _percentile(values: Sequence[float], pct: float) -> float:
  """Computes linear-interpolated percentile for a sequence of floats."""
  if not values:
    return 0.0
  ordered = sorted(values)
  idx = (len(ordered) - 1) * (pct / 100.0)
  lo, hi = int(idx), min(int(idx) + 1, len(ordered) - 1)
  return ordered[lo] * (1.0 - (idx - lo)) + ordered[hi] * (idx - lo)


def _extract_json(text: str) -> dict[str, Any]:
  """Parses a JSON object from raw or markdown-fenced model output."""
  cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.DOTALL)
  for candidate in (cleaned, (re.search(r"\{.*\}", cleaned, flags=re.DOTALL) or [None])[0]):
    if not candidate:
      continue
    try:
      parsed = json.loads(candidate)
      if isinstance(parsed, dict):
        return parsed
    except json.JSONDecodeError:
      continue
  return {}


def _resolve_api_key(api_key: str | None) -> str | None:
  """Resolves ``GEMINI_API_KEY`` from explicit argument, env, or repo ``.env``."""
  if api_key:
    return api_key
  if (env_path := Path(__file__).resolve().parents[2] / ".env").is_file():
    load_dotenv(dotenv_path=env_path)
  return os.environ.get("GEMINI_API_KEY") or None


def _bfs_discovered_paths(
    fog: SimpleFogMap, start_room: int, avoid_guards: bool
) -> dict[int, list[tuple[str, int]]]:
  """Computes shortest room-level paths over discovered ``SimpleFogMap`` exits."""
  if start_room not in fog.rooms:
    return {}
  paths: dict[int, list[tuple[str, int]]] = {start_room: []}
  q: deque[int] = deque([start_room])
  while q:
    rm = q.popleft()
    for d in _DIRS:
      dst = int(fog.rooms[rm]["room_links"].get(d, 0) or 0)
      if dst not in fog.rooms or dst in paths or not fog.open_exit_rows(rm, d):
        continue
      if avoid_guards and fog.rooms[dst].get("guard_alive"):
        continue
      paths[dst] = paths[rm] + [(d, dst)]
      q.append(dst)
  return paths


def _landmark_hints(
    fog: SimpleFogMap, room: int, have_sword: bool | int,
    pressed: set[tuple[int, int, int]], target_exits: set[int],
) -> str:
  """Formats shortest discovered paths from ``room`` to active landmarks."""
  paths = _bfs_discovered_paths(fog, room, avoid_guards=not bool(have_sword))
  hints: list[str] = []
  for rm, p in sorted(paths.items(), key=lambda x: (len(x[1]), x[0])):
    info = fog.rooms[rm]
    via = f"GO_{p[0][0].upper()}" if p else "HERE"
    route = "->".join(str(n) for _, n in p) or str(rm)
    if not have_sword and info.get("swords"):
      hints.append(f"SWORD@rm{rm}({len(p)}h via {via}: {route})")
    if any((rm, b[0], b[1]) not in pressed for b in info.get("buttons", ())):
      hints.append(f"BTN@rm{rm}({len(p)}h via {via}: {route})")
    if rm in target_exits:
      hints.append(f"TARGET_EXIT@rm{rm}({len(p)}h via {via}: {route})")
  return "; ".join(hints) or "none"


def format_discovered_graph(fog: SimpleFogMap, start_room: int, have_sword: bool | int) -> str:
  """Formats discovered ``SimpleFogMap`` rooms, landmarks, and BFS hints."""
  target_exits = {r for r in fog.exit_rooms if not (len(fog.exit_rooms) > 1 and r == start_room)}
  lines = [f"start_room={start_room} have_sword={int(bool(have_sword))}"]
  for rm, info in sorted(fog.rooms.items()):
    exits = [
        f"{d}->rm{dst}" for d in _DIRS
        if (dst := int(info["room_links"].get(d, 0) or 0)) in fog.rooms and fog.open_exit_rows(rm, d)
    ]
    tags = [
        t for t, cond in (
            ("SWORD", info.get("swords")),
            ("GUARD_ALIVE", info.get("guard_alive")),
            (f"BTN{info.get('buttons')}", info.get("buttons")),
            ("TARGET_EXIT_DOOR", rm in target_exits),
            ("START", rm == start_room),
            ("DEAD_END", not exits and rm not in target_exits and not info.get("swords") and not info.get("buttons")),
        ) if cond
    ]
    lines.append(f"rm{rm}{' [' + ','.join(tags) + ']' if tags else ''}: exits=[{', '.join(exits)}]")
  lines.append("shortest_paths: " + _landmark_hints(fog, start_room, have_sword, set(), target_exits))
  return "\n".join(lines)


class AgySdkStrategist:
  """Stateful read-only strategist backed by ``google.antigravity.Agent``."""

  def __init__(
      self, model: str = _DEFAULT_MODEL, api_key: str | None = None,
      agent_factory: Callable[[LocalAgentConfig], Any] | None = None,
      rpm_limit: int = 14,
  ) -> None:
    """Initializes read-only ``LocalAgentConfig`` with zero write tools."""
    self._config = LocalAgentConfig(
        system_instructions=_SYSTEM_INSTRUCTIONS,
        capabilities=CapabilitiesConfig(
            enable_subagents=False, agent_behavior=AgentBehavior.MINIMAL, enabled_tools=[],
        ),
        model=model,
        api_key=_resolve_api_key(api_key),
    )
    self._agent_factory = agent_factory or Agent
    self._agent_cm: Any = None
    self._agent: Any = None
    self._rpm_limit = rpm_limit
    self._call_times: deque[float] = deque()
    self.sdk_calls = 0
    self.latencies_ms: list[float] = []

  async def __aenter__(self) -> "AgySdkStrategist":
    self._agent_cm = self._agent_factory(self._config)
    self._agent = await self._agent_cm.__aenter__()
    return self

  async def __aexit__(self, *exc: Any) -> None:
    if self._agent_cm is not None:
      await self._agent_cm.__aexit__(*exc)
      self._agent_cm = self._agent = None

  async def _chat_text(self, prompt: str) -> tuple[str, float]:
    if self._agent is None:
      raise RuntimeError("AgySdkStrategist must be used inside 'async with'.")
    for attempt in range(3):
      if self._rpm_limit > 0:
        now = time.monotonic()
        while self._call_times and now - self._call_times[0] >= 61.0:
          self._call_times.popleft()
        if len(self._call_times) >= self._rpm_limit:
          wait_s = 61.0 - (now - self._call_times[0])
          logging.info("RPM guard (%d/min): sleeping %.1fs before next SDK call.", self._rpm_limit, wait_s)
          await asyncio.sleep(max(0.1, wait_s))
      t0 = time.monotonic()
      self._call_times.append(t0)
      try:
        resp = await self._agent.chat(prompt)
        text = await resp.text()
        lat_ms = (time.monotonic() - t0) * 1000.0
        self.sdk_calls += 1
        self.latencies_ms.append(lat_ms)
        return text, lat_ms
      except Exception as exc:
        msg = str(exc)
        if attempt == 2 or not any(k in msg for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
          raise
        m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
        delay = min(65.0, (float(m.group(1)) + 2.0) if m else (30.0 if "429" in msg else 5.0))
        logging.warning("Transient SDK error (%s); sleeping %.1fs before retry.", type(exc).__name__, delay)
        await asyncio.sleep(delay)
    raise RuntimeError("Unreachable retry loop")

  async def plan_route(self, fog: SimpleFogMap, start_room: int, have_sword: bool | int) -> dict[str, Any]:
    """Asks the persistent Agent for a structured JSON room-by-room plan."""
    graph_txt = format_discovered_graph(fog, start_room, have_sword)
    prompt = (
        "Plan the shortest valid route over ONLY these discovered rooms.\n"
        f"{graph_txt}\n\nRespond with JSON only:\n"
        '{"waypoints": [{"room": <int>, "objective": "<PICKUP_SWORD|FIGHT_GUARD|'
        'PRESS_BUTTON|ENTER_EXIT_DOOR|GO_LEFT|GO_RIGHT|GO_UP|GO_DOWN>", '
        '"note": "<brief>"}], "summary": "<1 sentence>"}'
    )
    raw, lat_ms = await self._chat_text(prompt)
    parsed = _extract_json(raw)
    wps = [
        {"room": int(wp["room"]), "objective": str(wp.get("objective", "")).upper(), "note": str(wp.get("note", ""))}
        for wp in (parsed.get("waypoints") if isinstance(parsed.get("waypoints"), list) else ())
        if isinstance(wp, Mapping) and int(wp.get("room", 0) or 0) in fog.rooms
    ]
    return {"waypoints": wps, "summary": str(parsed.get("summary", "")), "latency_ms": round(lat_ms, 1), "raw_text": raw}

  async def choose_next_goal(
      self, state_summary: str | Mapping[str, Any], available_goals: Mapping[str, str] | Sequence[str],
  ) -> GoalDecision:
    """Chooses one valid goal from ``available_goals`` using agent memory."""
    goals_map = dict(available_goals) if isinstance(available_goals, Mapping) else {str(g): str(g) for g in available_goals}
    if not goals_map:
      raise ValueError("available_goals must be non-empty.")
    summary_str = json.dumps(dict(state_summary), sort_keys=True) if isinstance(state_summary, Mapping) else str(state_summary)
    options_str = "\n".join(f"- {k}: {v}" for k, v in goals_map.items())
    prompt = (
        f"Current state:\n{summary_str}\n\nAllowed goals (choose ONE key):\n"
        f'{options_str}\n\nRespond with JSON only: {{"goal": "<KEY>", "reasoning": "<brief>"}}'
    )
    raw, lat_ms = await self._chat_text(prompt)
    parsed = _extract_json(raw)
    chosen, reasoning = str(parsed.get("goal", "")).strip().upper(), str(parsed.get("reasoning", "")).strip()
    if chosen in goals_map:
      return GoalDecision(goal=chosen, reasoning=reasoning, latency_ms=lat_ms)
    for key in goals_map:
      if key in raw.upper():
        return GoalDecision(goal=key, reasoning=reasoning or "matched_text", latency_ms=lat_ms)
    fallback = next(iter(goals_map))
    return GoalDecision(goal=fallback, reasoning=reasoning or f"fallback_to_{fallback}", latency_ms=lat_ms, used_fallback=True)


def _exit_switch_rooms(fog: SimpleFogMap, target_exits: set[int]) -> set[int]:
  """Determines which rooms hold buttons that unlock ``target_exits``."""
  if direct := {r for r in target_exits if fog.rooms.get(r, {}).get("buttons")}:
    return direct
  if adjacent := {
      rm for rm, info in fog.rooms.items()
      if info.get("buttons") and any(int(info["room_links"].get(d, 0) or 0) in target_exits for d in _DIRS)
  }:
    return adjacent
  return {rm for rm, info in fog.rooms.items() if info.get("buttons")}


def _sim_goals(
    fog: SimpleFogMap, room: int, have_sword: bool,
    swords: Mapping[int, list[tuple[int, int]]], guard_alive: Mapping[int, bool],
    pressed: set[tuple[int, int, int]], target_exits: set[int], exit_open: bool,
) -> dict[str, str]:
  """Computes valid offline-simulator transitions for the current room."""
  info, goals = fog.rooms[room], {}
  if not have_sword and swords.get(room):
    goals["PICKUP_SWORD"] = f"Pick up sword in rm{room}"
  if have_sword and guard_alive.get(room):
    return {"FIGHT_GUARD": f"Defeat guard in rm{room}"}
  if room in target_exits and exit_open:
    goals["ENTER_EXIT_DOOR"] = f"Enter open exit door in rm{room}"
  for br, bc in info.get("buttons", ()):
    if (room, br, bc) not in pressed:
      goals["PRESS_BUTTON"] = f"Press switch ({br},{bc}) in rm{room}"
      break
  for d in _DIRS:
    dst = int(info["room_links"].get(d, 0) or 0)
    if dst in fog.rooms and fog.open_exit_rows(room, d) and (have_sword or not guard_alive.get(dst)):
      goals[f"GO_{d.upper()}"] = f"Move {d} to rm{dst}"
  return goals


async def _simulate_known_map_async(
    map_path: str | Path, start_room: int, start_have_sword: bool | int,
    max_moves: int = 60, model: str = _DEFAULT_MODEL,
    strategist_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
  """Runs an offline closed-loop simulation using ``AgySdkStrategist``."""
  fog = SimpleFogMap.load(map_path)
  if start_room not in fog.rooms:
    raise ValueError(f"start_room={start_room} not in map {map_path}")
  room, have_sword = start_room, bool(start_have_sword)
  swords = {rm: list(info.get("swords", ())) for rm, info in fog.rooms.items()}
  guard_alive = {rm: bool(info.get("guard_alive")) for rm, info in fog.rooms.items()}
  target_exits = {r for r in fog.exit_rooms if not (len(fog.exit_rooms) > 1 and r == start_room)}
  switch_rooms = _exit_switch_rooms(fog, target_exits)
  exit_open, pressed, trajectory, visited_order = not switch_rooms, set(), [], [room]
  seen_states = {(room, have_sword, exit_open, frozenset(pressed), frozenset(k for k, v in guard_alive.items() if v))}
  loops, cleared = 0, False
  async with (strategist_factory or (lambda: AgySdkStrategist(model=model)))() as strategist:
    plan = await strategist.plan_route(fog, start_room, have_sword)
    for move_idx in range(1, max_moves + 1):
      goals = _sim_goals(fog, room, have_sword, swords, guard_alive, pressed, target_exits, exit_open)
      if not goals:
        break
      if len(goals) == 1:
        chosen, reasoning, used_fb = next(iter(goals)), "only_valid_goal", False
      else:
        hints = _landmark_hints(fog, room, have_sword, pressed, target_exits)
        summary = f"move={move_idx} room=rm{room} have_sword={int(have_sword)} exit_open={int(exit_open)} visited={visited_order[-8:]} hints=[{hints}]"
        dec = await strategist.choose_next_goal(summary, goals)
        chosen, reasoning, used_fb = dec.goal, dec.reasoning, dec.used_fallback
      prev_room = room
      if chosen == "PICKUP_SWORD":
        have_sword, swords[room] = True, []
      elif chosen == "FIGHT_GUARD":
        guard_alive[room] = False
      elif chosen == "PRESS_BUTTON":
        btn = next(b for b in fog.rooms[room]["buttons"] if (room, b[0], b[1]) not in pressed)
        pressed.add((room, btn[0], btn[1]))
        exit_open = exit_open or (room in switch_rooms)
      elif chosen == "ENTER_EXIT_DOOR":
        cleared = True
      elif chosen.startswith("GO_"):
        room = int(fog.rooms[room]["room_links"][chosen[3:].lower()])
        visited_order.append(room)
      trajectory.append({"move": move_idx, "from_room": prev_room, "to_room": room, "goal": chosen, "reasoning": reasoning, "used_fallback": used_fb})
      logging.info("Move %d: rm%d -> %s -> rm%d (%s)", move_idx, prev_room, chosen, room, reasoning)
      if cleared:
        break
      state_key = (room, have_sword, exit_open, frozenset(pressed), frozenset(k for k, v in guard_alive.items() if v))
      loops += int(state_key in seen_states)
      seen_states.add(state_key)
    lats, sdk_calls = list(strategist.latencies_ms), strategist.sdk_calls
  return {
      "map_path": str(map_path), "cleared": cleared, "moves": len(trajectory),
      "loops": loops, "rooms_visited": visited_order, "unique_rooms": sorted(set(visited_order)),
      "sdk_calls": sdk_calls, "p50_latency_ms": round(_percentile(lats, 50.0), 1),
      "p95_latency_ms": round(_percentile(lats, 95.0), 1), "plan": plan, "trajectory": trajectory,
  }


def simulate_known_map(
    map_path: str | Path, start_room: int, start_have_sword: bool | int,
    max_moves: int = 60, model: str = _DEFAULT_MODEL,
    strategist_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
  """Synchronous entrypoint for the offline known-map simulator."""
  return asyncio.run(_simulate_known_map_async(map_path, start_room, start_have_sword, max_moves, model, strategist_factory))


def main(argv: Sequence[str]) -> None:
  """Abseil CLI entrypoint to benchmark ``AgySdkStrategist`` on a known map."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected arguments: {argv[1:]}")
  f = flags.FLAGS
  print(json.dumps(simulate_known_map(f.map_path, f.start_room, f.have_sword, f.max_moves, f.model), indent=2))


if __name__ == "__main__":
  flags.DEFINE_string("map_path", None, "Path to discovered map JSON.")
  flags.DEFINE_integer("start_room", 1, "Starting room ID.", lower_bound=1)
  flags.DEFINE_integer("have_sword", 0, "Initial sword flag (0 or 1).")
  flags.DEFINE_integer("max_moves", 60, "Maximum simulated moves.", lower_bound=1)
  flags.DEFINE_string("model", _DEFAULT_MODEL, "Gemini model for SDK Agent.")
  flags.mark_flag_as_required("map_path")
  app.run(main)
