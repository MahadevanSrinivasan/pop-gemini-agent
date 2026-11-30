"""Room-goal Gemini Decisions policy and closed-loop navigator controller."""

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
from typing import Any

from absl import logging
from dotenv import load_dotenv
from google import genai

from pop_agent.decisions_policy import _did_open_visible_gate, _gate_signature
from pop_agent.recorder import BackgroundFrameRecorder
from pop_agent.room_navigator import available_room_goals, next_motor_step
from pop_agent.strategist import is_noop_step, percentile
from pop_agent.world_map import FogOfWarMap

_GOAL_INSTRUCTIONS = "Select the single best room-level goal for Prince of Persia based on fog_of_war, target_exit_dir, and recent history. Pick up S when unarmed, press B/b to open closed gates/exit_doors, fight guards only with sword, and enter open exit_door."


class RoomGoalsPolicy:
  """Queries Gemini Decisions API over reachable room-level goals."""

  def __init__(self, client: Any | None = None, model: str = "gemini-decision-1", api_key: str | None = None) -> None:
    """Initializes the policy with a GenAI client or ``GEMINI_API_KEY``."""
    self._model = model
    if client is not None: self._client = client; return
    env_file = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(dotenv_path=env_file if env_file.is_file() else None)
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key: raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")
    self._client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})

  @property
  def model(self) -> str:
    """Returns the configured Decisions API model identifier."""
    return self._model

  def decide(self, state: Mapping[str, Any], criteria: Mapping[str, str], world_map: FogOfWarMap,
             history: Sequence[tuple[Any, ...]] = (), target_exit_dir: str = "") -> tuple[str, float, float, dict[str, float]]:
    """Selects a goal from ``criteria``, skipping the API call when ``len == 1``."""
    if not criteria: raise ValueError("criteria must be non-empty.")
    if len(criteria) == 1: only = next(iter(criteria)); return only, 1.0, 0.0, {only: 1.0}
    room, kid, guard = int(state.get("drawn_room", 0) or 0), state.get("kid", {}), state.get("guard", {})
    have_sword = 1 if state.get("have_sword") else 0
    hist = "; ".join(f"rm{h[0]} c{h[1]}r{h[2]}:{h[3]}->{h[4]}" for h in history[-6:])
    overlay = "\n".join(f"r{i}:{r}" for i, r in enumerate(state.get("grid_overlay", [])))
    prompt = f"target_exit_dir: {target_exit_dir or 'none'}\n{world_map.frontier_summary(room, have_sword)}\nlevel={state.get('level')} room={room} c={kid.get('col')} r={kid.get('row')} hp={state.get('hitp_curr')} have_sword={have_sword} guard=(rm={guard.get('room')},alive={guard.get('alive')})\ngrid_overlay:\n{overlay}\nhistory: {hist or 'none'}"
    q = {"goal": {"type": "choice", "instructions": _GOAL_INSTRUCTIONS, "criteria": dict(criteria)}}
    for attempt in range(3):
      try:
        t0 = time.monotonic(); resp = self._client.decisions.create(model=self._model, input=prompt, questions=q); break
      except Exception:
        if attempt == 2: raise
        time.sleep(0.5)
    latency_ms = (time.monotonic() - t0) * 1000.0
    answers = getattr(resp, "answers", None) or (resp.get("answers") if isinstance(resp, Mapping) else None)
    if not answers or "goal" not in answers: raise RuntimeError("Decisions API response missing 'goal' answer.")
    ans = answers["goal"]; is_map = isinstance(ans, Mapping)
    choice, conf = str(ans["choice"] if is_map else ans.choice), float(ans["confidence"] if is_map else ans.confidence)
    raw_probs = (ans.get("probabilities", {}) if is_map else getattr(ans, "probabilities", {})) or {}
    probs = {str(k): float(v) for k, v in raw_probs.items()}
    if choice not in criteria:
      cands = [(k, v) for k, v in probs.items() if k in criteria]
      choice, conf = max(cands, key=lambda x: x[1]) if cands else (next(iter(criteria)), 1.0)
    return choice, conf, latency_ms, probs


def execute_motor_step(bridge: Any, skill: str, kwargs: Mapping[str, Any], state: Mapping[str, Any]) -> str:
  """Executes one concrete motor step on ``bridge`` and returns a compact status."""
  kid, guard, room = state.get("kid", {}), state.get("guard", {}), int(state.get("drawn_room", 0) or 0)
  same_row_guard = bool(guard.get("alive")) and int(guard.get("room", 0) or 0) == room and guard.get("row") == kid.get("row")
  if kid.get("sword") == 2 and skill != "fight_guard" and not same_row_guard: bridge.send_macro("sheathe")
  if skill == "pickup":
    res = bridge.send_macro("pickup")
    return f"picked_up:{res.get('status', 'ok')}" if isinstance(res, Mapping) else "picked_up"
  if skill == "enter_exit_door":
    col = int(kwargs.get("col", kid.get("col", 0)))
    if kid.get("col") != col:
      res = bridge.send_skill("walk_to", col=col)
      if isinstance(res, Mapping) and res.get("status") not in ("ok", "reached", None):
        k_after = int(bridge.get_state().get("kid", {}).get("col", kid.get("col", 0)))
        if abs(k_after - col) > 1: return f"{res.get('status')}:{res.get('reason')}"
    bridge.send_events([{"key": "UP", "down": True}, {"sleep": 0.25}, {"key": "UP", "down": False}]); time.sleep(2.4)
    bridge.send_events([{"key": "SPACE", "down": True}, {"sleep": 0.10}, {"key": "SPACE", "down": False}]); time.sleep(0.8)
    return "entered_exit_door"
  if skill == "safe_hang_drop":
    grid, row, col, kx = state.get("grid", []), int(kid.get("row", 0)), int(kid.get("col", 0)), int(kid.get("x", 0) or 0)
    dc, key = (-1, "LEFT") if kwargs.get("dir") == "L" else (1, "RIGHT")
    at_edge = col in (-1, 10) or (col >= 8 and kx < 100) or (col <= 1 and kx >= 140)
    if at_edge or (0 <= row < len(grid) and 0 <= col + 2 * dc < len(str(grid[row])) and str(grid[row])[col + 2 * dc] in ("W", "G")):
      bridge.send_events([{"key": key, "down": True}, {"sleep": 0.95 if at_edge else 0.65}, {"key": key, "down": False}]); time.sleep(0.5); return "ok:step_drop"
    res = bridge.send_skill(skill, **dict(kwargs))
    return f"{res.get('status')}:{res.get('reason')}" if isinstance(res, Mapping) else str(res)
  if skill == "walk_to" and kid.get("col") in (-1, 10) and kwargs.get("col") == kid.get("col"):
    k = "LEFT" if kwargs["col"] == -1 else "RIGHT"
    bridge.send_events([{"key": k, "down": True}, {"sleep": 0.35}, {"key": k, "down": False}]); time.sleep(0.3)
    return "reached:room_edge_step"
  res = bridge.send_skill(skill, **dict(kwargs))
  return f"{res.get('status')}:{res.get('reason')}" if isinstance(res, Mapping) else str(res)


def _is_failed_status(status: str) -> bool:
  """Returns ``True`` when a motor skill outcome indicates failure or blockage."""
  low = status.lower()
  return (low.startswith("failed:") and low != "failed:died") or any(t in low for t in ("climbed=false", "max_retries", "wall_blocked", "did_not_drop"))


def run_room_goals_loop(bridge: Any, policy: RoomGoalsPolicy, max_turns: int = 160, record_dir: str | Path | None = None) -> dict[str, Any]:
  """Runs the closed-loop room-goal + Dijkstra motor controller against ``bridge``."""
  init_state = bridge.get_state()
  start_level, have_sword_start = int(init_state.get("level", 1)), int(bool(init_state.get("have_sword", 0)))
  have_sword_end, world_map = have_sword_start, FogOfWarMap()
  extra_visited, history, latencies_ms, samples, deaths, guards_defeated, turns_run, cleared = set(), [], [], [], 0, 0, 0, False
  prev_room, prev_sword, prev_gates, last_launch, last_walk = None, None, None, None, None
  seen_rooms, room_trace, pp_turns, pp_room = set(), [], 0, None
  blocked_steps: dict[tuple[int, int, int], set[tuple[str, tuple[tuple[str, Any], ...]]]] = {}
  base_url = getattr(bridge, "base_url", None); rec_url = base_url if isinstance(base_url, str) and base_url else "http://192.168.86.57:8765"
  with (BackgroundFrameRecorder(rec_url, record_dir) if record_dir else nullcontext()) as rec:
    for turn in range(1, max_turns + 1):
      state = bridge.get_state()
      for _ in range(5):
        k_s, g_s = state.get("kid", {}), state.get("grid", [])
        kr, kc = k_s.get("row"), k_s.get("col")
        mid_pit = isinstance(kr, int) and isinstance(kc, int) and 0 <= kr < len(g_s) and 0 <= kc < len(str(g_s[kr])) and str(g_s[kr])[kc] == "_" and (k_s.get("action") in (3, 4) or int(k_s.get("fall_y", 0) or 0) != 0)
        if not k_s.get("alive", True) or (kr in (0, 1, 2) and not mid_pit): break
        time.sleep(0.35); state = bridge.get_state()
      have_sword_end = int(bool(state.get("have_sword", have_sword_end)))
      if int(state.get("level", start_level)) > start_level: cleared = True; break
      room, kid = int(state.get("drawn_room", 0) or 0), state.get("kid", {})
      if not kid.get("alive", True):
        deaths += 1; world_map.observe(state, died=True); blocked_steps.clear()
        g = state.get("guard", {})
        if last_launch is not None and last_launch[2].startswith("safe_hang_drop") and not (g.get("alive") and int(g.get("room", 0) or 0) == room and g.get("row") == kid.get("row")):
          world_map.record_fatal_action(*last_launch)
        last_launch = None; last_walk = None; room_trace.clear(); pp_turns = 0; pp_room = None
        logging.warning("Kid died in rm=%d (deaths=%d); restarting level.", room, deaths)
        time.sleep(1.2); bridge.send_macro("restart_level"); time.sleep(0.8); world_map.reset_dynamic_state()
        history.append((room, kid.get("col"), kid.get("row"), "restart", "kid_died")); continue
      is_new = room > 0 and room not in seen_rooms
      if room > 0: seen_rooms.add(room)
      if (prev_sword is not None and have_sword_end != prev_sword) or is_new:
        room_trace, pp_turns, pp_room = ([room] if room > 0 else []), 0, None
      elif room > 0 and (not room_trace or room != room_trace[-1]):
        room_trace.append(room)
        if len(room_trace) >= 4 and room_trace[-4] == room_trace[-2] and room_trace[-3] == room_trace[-1] and room_trace[-4] != room_trace[-3]:
          pp_turns, pp_room = 4, room
        elif pp_room is not None and room != pp_room: pp_turns, pp_room = 0, None
      world_map.observe(state, died=False); gate_sig = _gate_signature(state)
      if prev_gates is not None and gate_sig != prev_gates and room == prev_room:
        world_map.clear_room_exit_blocks(room); blocked_steps.clear()
      prev_room, prev_sword, prev_gates = room, have_sword_end, gate_sig

      cur_pos, pre_x = (room, int(kid.get("row", 0)), int(kid.get("col", 0))), int(kid.get("x", 0))
      goals = available_room_goals(state, world_map)
      if not goals:
        world_map.clear_room_exit_blocks(room); blocked_steps.clear(); goals = available_room_goals(state, world_map)
        if not goals: break
      if pp_turns > 0 and len(room_trace) >= 2 and room == room_trace[-1]:
        pp_masked = {f"GO_{d.upper()}" for d in ("left", "right", "up", "down") if int(state.get("room_links", {}).get(d, 0) or 0) == room_trace[-2]}
        goals = {k: v for k, v in goals.items() if k not in pp_masked} or goals
      if cur_pos in blocked_steps:
        non_blocked = {g: d for g, d in goals.items() if (lambda sk, kw: (sk, tuple(sorted(kw.items()))) not in blocked_steps[cur_pos])(*next_motor_step(state, g, world_map))}
        if non_blocked: goals = non_blocked
        else: blocked_steps.pop(cur_pos, None)
      goal, conf, lat_ms, _ = policy.decide(state, goals, world_map, history, world_map.recommended_exit_dir(room, have_sword_end))
      latencies_ms.append(lat_ms); skill, kwargs = next_motor_step(state, goal, world_map)
      if len(samples) < 10: samples.append({"turn": turn, "room": room, "goal": goal, "skill": skill, "confidence": round(conf, 4), "latency_ms": round(lat_ms, 1)})
      last_launch = (room, cur_pos[1], f"{skill}_{kwargs['dir']}" if "dir" in kwargs else skill)
      row_val, col_val = cur_pos[1], cur_pos[2]
      w_col = kwargs.get("col") if skill == "walk_to" and kwargs.get("col") not in (-1, 10) else None
      did_macro = w_col is not None and last_walk == (room, row_val, int(w_col)) and abs(int(w_col) - col_val) == 1
      if did_macro:
        want_d, mac = ("L", "step_left") if int(w_col) < col_val else ("R", "step_right")
        if kid.get("dir") != want_d: bridge.send_macro(mac); time.sleep(0.35)
        res = bridge.send_macro(mac); time.sleep(0.35)
        status = f"macro:{res.get('status', 'ok')}" if isinstance(res, Mapping) else "macro:step"
      else:
        status = execute_motor_step(bridge, skill, kwargs, state)
      last_walk = (room, row_val, int(w_col)) if w_col is not None and not did_macro else None
      guards_defeated += int(status == "ok:guard_defeated")
      if goal == "PRESS_BUTTON" and not status.lower().startswith(("failed:", "timeout")): world_map.clear_all_exit_blocks()
      if status == "stopped:wall_blocked" and skill == "walk_to" and kwargs.get("col") in (-1, 10):
        world_map.mark_exit_blocked(room, row_val, "left" if kwargs["col"] == -1 else "right")
      elif status == "failed:no_climbable_ledge" and skill == "climb_ledge" and col_val in (0, 9) and ((col_val == 0 and kwargs.get("dir") == "L") or (col_val == 9 and kwargs.get("dir") == "R")):
        world_map.mark_exit_blocked(room, row_val, "left" if col_val == 0 else "right")
      logging.info("Turn %d rm=%d c=%d r=%d -> %s/%s (%.3f, %.1fms) => %s", turn, room, col_val, row_val, goal, skill, conf, lat_ms, status); turns_run = turn
      post = bridge.get_state(); have_sword_end = int(bool(post.get("have_sword", have_sword_end))); grid = state.get("grid", [])
      if goal == "GO_DOWN" and skill == "walk_to" and row_val == 2 and isinstance(kwargs.get("col"), int):
        tc, pk, pgrid = kwargs["col"], post.get("kid", {}), post.get("grid", [])
        if 0 <= tc < 10 and len(grid) > 2 and len(str(grid[2])) > tc and str(grid[2])[tc] == "L" and int(post.get("drawn_room", room) or room) == room and int(pk.get("row", 0)) == 2 and len(pgrid) > 2 and 0 <= int(pk.get("col", 0)) < len(str(pgrid[2])) and str(pgrid[2])[int(pk.get("col", 0))] == "L":
          time.sleep(0.6); post = bridge.get_state(); have_sword_end = int(bool(post.get("have_sword", have_sword_end)))
      if int(post.get("level", start_level)) > start_level: cleared = True; break
      post_kid = post.get("kid", {})
      post_pos = (int(post.get("drawn_room", room) or room), int(post_kid.get("row", 0)), int(post_kid.get("col", 0)))
      on_btn = post_pos[0] == room and 0 <= post_pos[1] < len(grid) and 0 <= post_pos[2] < len(str(grid[post_pos[1]])) and str(grid[post_pos[1]])[post_pos[2]] in ("B", "b")
      h_goal = f"approach_{goal}" if skill == "walk_to" and ((goal == "PRESS_BUTTON" and not on_btn) or goal in ("PICKUP_SWORD", "ENTER_EXIT_DOOR")) else goal
      history.append((room, col_val, row_val, f"{h_goal}:{skill}", status))
      failed = _is_failed_status(status)
      if goal == "PRESS_BUTTON" and not failed and on_btn:
        pg = post.get("gates", []); ex_g = [g for g in pg if g.get("type") == "exit_door"]
        in_closed = any(not g.get("is_open") for g in pg if g.get("type") != "exit_door") or (bool(ex_g) and not any(g.get("is_open") for g in ex_g))
        opened, any_open = _did_open_visible_gate(state, post), any(g.get("is_open") for g in pg)
        if opened or status != "reached:already_at_col" or not any_open or in_closed:
          world_map.record_button_pressed(room, post_pos[1], post_pos[2], opened_gate=opened or (any_open and not in_closed))
        if status == "reached:already_at_col": blocked_steps.setdefault(cur_pos, set()).add((skill, tuple(sorted(kwargs.items()))))
        else: blocked_steps.clear()
      elif post_pos[0] != room and not failed: blocked_steps.clear()
      elif failed or (skill == "fight_guard" and status == "stopped:pit_in_front") or (skill not in ("walk_to", "fight_guard", "pickup", "enter_exit_door") and post_pos == cur_pos) or (skill != "fight_guard" and is_noop_step(cur_pos, post_pos, pre_x, int(post_kid.get("x", 0)), status)):
        blocked_steps.setdefault(cur_pos, set()).add((skill, tuple(sorted(kwargs.items()))))
      if post_pos[0] > 0: extra_visited.add(post_pos[0])
      if pp_turns > 0:
        pp_turns -= 1; room_trace, pp_room = (([room] if room > 0 else []), None) if pp_turns == 0 else (room_trace, pp_room)
  if record_dir: (Path(record_dir).parent / f"level{start_level}_discovered_map.json").write_text(json.dumps(world_map.to_dict(), indent=2), encoding="utf-8")
  return {"model": policy.model, "start_level": start_level, "have_sword_start": have_sword_start, "have_sword_end": have_sword_end,
          "turns": turns_run, "visited_rooms": sorted(set(world_map.visited_rooms) | extra_visited), "guards_defeated": guards_defeated,
          "deaths": deaths, "cleared": cleared, "p50_latency_ms": round(percentile(latencies_ms, 50.0), 1),
          "p95_latency_ms": round(percentile(latencies_ms, 95.0), 1), "frames_saved": rec.frames_saved if rec is not None else 0, "sample_decisions": samples}
