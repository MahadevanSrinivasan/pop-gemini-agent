"""Two-speed hybrid Prince of Persia agent: System 1 (Decisions) + System 2 (SDK)."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import inspect
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
from dotenv import load_dotenv
from google import genai

from pop_agent.agy_sdk_strategist import AgySdkStrategist
from pop_agent.agy_sdk_strategist import GoalDecision
from pop_agent.agy_sdk_strategist import _exit_switch_rooms
from pop_agent.agy_sdk_strategist import _extract_json
from pop_agent.agy_sdk_strategist import _landmark_hints
from pop_agent.agy_sdk_strategist import _percentile
from pop_agent.agy_sdk_strategist import _sim_goals
from pop_agent.agy_sdk_strategist import format_discovered_graph
from pop_agent.distill_features import TraceLogger
from pop_agent.distill_features import extract_candidate_features
from pop_agent.distill_features import extract_grid_tensor
from pop_agent.local_student import LocalStudentPolicy
from pop_agent.pi_client import PiBridgeClient
from pop_agent.recorder import BackgroundFrameRecorder
from pop_agent.recorder import finalize_video
from pop_agent.simple_agent import SimpleFogMap
from pop_agent.simple_agent import _DIRS
from pop_agent.simple_agent import _apply_uturn_mask
from pop_agent.simple_agent import _decide
from pop_agent.simple_agent import _exec_step
from pop_agent.simple_agent import _gsig
from pop_agent.simple_agent import _guard_live
from pop_agent.simple_agent import _pct
from pop_agent.simple_agent import _settle_fall
from pop_agent.simple_agent import _tiles
from pop_agent.simple_agent import available_goals
from pop_agent.simple_agent import next_step

DEFAULT_S1_MODEL = "gemini-decision-1"
DEFAULT_S2_MODEL = "gemini-3.5-flash-lite"
DEFAULT_S2_CONF_THRESHOLD = 0.78
DEFAULT_STUDENT_MARGIN = 0.25
MAX_LESSONS = 12
MAX_LESSON_CHARS = 120
_TRIGGER_REASONS = ("low_conf", "loop_or_stall", "milestone")


@dataclass(frozen=True)
class HybridDecision:
  """Combined System 0/1/2 goal decision for a single turn."""

  goal: str
  hud_label: str
  used_system2: bool
  trigger_reason: str | None
  s1_goal: str
  s1_confidence: float
  s1_latency_ms: float
  s1_calls: int
  s2_latency_ms: float = 0.0
  s2_reasoning: str = ""
  directive: str = ""
  used_system0: bool = False
  s0_calls: int = 0
  s0_latency_ms: float = 0.0
  s0_margin: float = 0.0
  s1_probs: dict[str, float] | None = None
  s2_override: bool = False


class _DecisionsEndpointProxy:
  """Intercepts ``decisions.create`` responses to capture candidate probabilities."""

  def __init__(self, inner: Any, owner: "_DecisionClientProxy") -> None:
    self._inner = inner
    self._owner = owner

  def create(self, **kwargs: Any) -> Any:
    resp = self._inner.create(**kwargs)
    answers = getattr(resp, "answers", None) or (
        resp.get("answers") if isinstance(resp, Mapping) else None
    )
    if isinstance(answers, Mapping) and "goal" in answers:
      ans = answers["goal"]
      raw_probs = (
          ans.get("probabilities", {})
          if isinstance(ans, Mapping)
          else getattr(ans, "probabilities", {})
      ) or {}
      if isinstance(raw_probs, Mapping):
        self._owner.last_probabilities = {
            str(k): float(v) for k, v in raw_probs.items()
        }
    return resp

  def __getattr__(self, name: str) -> Any:
    return getattr(self._inner, name)


class _LazyClientDecisions:
  """Lazily resolves a ``genai.Client`` on first ``decisions.create`` call."""

  def __init__(self, factory: Callable[[], Any]) -> None:
    self._factory = factory
    self._client: Any | None = None

  def _resolve(self) -> Any:
    if self._client is None:
      self._client = self._factory()
    return self._client

  def create(self, **kwargs: Any) -> Any:
    return self._resolve().decisions.create(**kwargs)


class _LazyDecisionClient:
  """Minimal lazy wrapper around ``_default_s1_client`` for System 0 fast paths."""

  def __init__(self, factory: Callable[[], Any]) -> None:
    self.decisions = _LazyClientDecisions(factory)


class _DecisionClientProxy:
  """Wraps a ``genai.Client`` (or mock) while capturing System 1 probabilities."""

  def __init__(self, inner: Any) -> None:
    self._inner = inner
    self.last_probabilities: dict[str, float] = {}
    self.decisions = _DecisionsEndpointProxy(inner.decisions, self)

  def __getattr__(self, name: str) -> Any:
    return getattr(self._inner, name)


class _SyncStrategistSession:
  """Keeps an async ``AgySdkStrategist`` session alive across synchronous turns."""

  def __init__(self, factory: Callable[[], AgySdkStrategist]) -> None:
    self._factory = factory
    self._loop: asyncio.AbstractEventLoop | None = None
    self._thread: threading.Thread | None = None
    self._strategist: AgySdkStrategist | None = None

  def __enter__(self) -> "_SyncStrategistSession":
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run_loop() -> None:
      asyncio.set_event_loop(loop)
      ready.set()
      loop.run_forever()

    thread = threading.Thread(
        target=_run_loop, name="hybrid-s2-loop", daemon=True
    )
    thread.start()
    ready.wait()
    self._loop = loop
    self._thread = thread
    strategist = self._factory()
    self._run(strategist.__aenter__())
    self._strategist = strategist
    return self

  def __exit__(self, *exc: Any) -> None:
    try:
      if self._strategist is not None and self._loop is not None:
        self._run(self._strategist.__aexit__(*exc))
    finally:
      if self._loop is not None:
        self._loop.call_soon_threadsafe(self._loop.stop)
      if self._thread is not None:
        self._thread.join(timeout=5.0)
      if self._loop is not None:
        self._loop.close()
      self._strategist = None
      self._loop = None
      self._thread = None

  def _run(self, coro: Any) -> Any:
    if self._loop is None:
      raise RuntimeError("Strategist session is not active.")
    return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

  def choose_next_goal(
      self, state_summary: str, goals: Mapping[str, str]
  ) -> GoalDecision:
    """Synchronously calls ``AgySdkStrategist.choose_next_goal`` on the loop."""
    if self._strategist is None:
      raise RuntimeError("Strategist session is not active.")
    return self._run(self._strategist.choose_next_goal(state_summary, goals))

  def ask_text(self, prompt: str) -> tuple[str, float]:
    """Synchronously sends a raw text prompt on the persistent agent session."""
    if self._strategist is None:
      raise RuntimeError("Strategist session is not active.")
    return self._run(self._strategist._chat_text(prompt))


def _atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
  """Atomically writes a JSON object via sibling ``.tmp`` + ``os.replace``."""
  dest = Path(path)
  dest.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = dest.with_name(f".{dest.name}.tmp")
  tmp_path.write_text(
      json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8"
  )
  os.replace(tmp_path, dest)


def _normalize_lesson_text(raw_text: str, max_chars: int = MAX_LESSON_CHARS) -> str:
  """Extracts a single concise sentence capped at ``max_chars`` characters."""
  cleaned = " ".join(str(raw_text).strip().strip('"').strip("'").split())
  if not cleaned:
    return ""
  first_sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0].strip()
  candidate = first_sentence or cleaned
  if len(candidate) <= max_chars:
    return candidate
  clipped = candidate[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:")
  return (clipped or candidate[: max_chars - 3]) + "..."


class LessonsNotebook:
  """Persistent per-level notebook of concise failure/stall lessons."""

  def __init__(
      self, path: str | Path = "", max_lessons: int = MAX_LESSONS
  ) -> None:
    """Initializes the notebook, loading persisted lessons if ``path`` exists."""
    self.path: Path | None = Path(path) if path else None
    self.max_lessons = max(1, int(max_lessons))
    self._levels: dict[int, list[dict[str, Any]]] = {}
    if self.path is not None and self.path.is_file():
      self._load_file(self.path)

  def _load_file(self, src: Path) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    raw_levels = data.get("levels", data) if isinstance(data, Mapping) else {}
    if not isinstance(raw_levels, Mapping):
      return
    for lvl_key, entries in raw_levels.items():
      try:
        lvl = int(lvl_key)
      except (TypeError, ValueError):
        continue
      if not isinstance(entries, Sequence):
        continue
      for item in entries:
        if isinstance(item, Mapping):
          self.add(
              level=lvl,
              room=int(item.get("room", 0) or 0),
              trigger=str(item.get("trigger", "unknown")),
              lesson=str(item.get("lesson", "")),
              persist=False,
          )

  @classmethod
  def load(
      cls, path: str | Path, max_lessons: int = MAX_LESSONS
  ) -> "LessonsNotebook":
    """Loads a ``LessonsNotebook`` from ``path`` (or empty if missing)."""
    return cls(path=path, max_lessons=max_lessons)

  def save(self, path: str | Path | None = None) -> None:
    """Atomically persists all per-level lessons to JSON."""
    target = Path(path) if path else self.path
    if target is None:
      return
    _atomic_write_json(
        target,
        {"levels": {str(k): v for k, v in sorted(self._levels.items())}},
    )

  def add(
      self,
      level: int,
      room: int,
      trigger: str,
      lesson: str,
      persist: bool = True,
  ) -> bool:
    """Adds a deduplicated, capped lesson for ``level`` and persists if configured."""
    clean = _normalize_lesson_text(lesson)
    if not clean:
      return False
    lvl = int(level)
    items = self._levels.setdefault(lvl, [])
    norm_key = " ".join(clean.lower().split())
    if any(" ".join(x["lesson"].lower().split()) == norm_key for x in items):
      return False
    items.append(
        {"room": int(room), "trigger": str(trigger).strip() or "unknown", "lesson": clean}
    )
    if len(items) > self.max_lessons:
      del items[: len(items) - self.max_lessons]
    if persist and self.path is not None:
      self.save()
    return True

  def for_level(
      self, level: int, limit: int | None = None
  ) -> list[dict[str, Any]]:
    """Returns stored lessons for ``level``, optionally limited to latest ``limit``."""
    items = list(self._levels.get(int(level), ()))
    if limit is not None and limit >= 0:
      items = items[-limit:] if limit > 0 else []
    return [dict(item) for item in items]


def _run_awaitable_sync(coro: Any) -> Any:
  """Runs an awaitable synchronously even if called inside an active event loop."""
  try:
    asyncio.get_running_loop()
  except RuntimeError:
    return asyncio.run(coro)
  result: list[Any] = []
  error: list[BaseException] = []

  def _runner() -> None:
    try:
      result.append(asyncio.run(coro))
    except BaseException as exc:  # pylint: disable=broad-except
      error.append(exc)

  thread = threading.Thread(target=_runner, daemon=True)
  thread.start()
  thread.join()
  if error:
    raise error[0]
  return result[0]


def reflect_on_failure(
    strategist: Any,
    level: int,
    room: int,
    recent_hist: Sequence[str],
    grid: Sequence[str],
    trigger: str,
) -> str:
  """Asks System 2 for one concise zero-spoiler lesson from failure telemetry.

  Args:
    strategist: ``AgySdkStrategist``, ``_SyncStrategistSession``, or mock.
    level: Current game level.
    room: Room ID where the death or stall occurred.
    recent_hist: Recent action/transition history strings.
    grid: Observed 3-row room tile grid.
    trigger: Failure trigger label (e.g., ``"death"`` or ``"loop_or_stall"``).

  Returns:
    Actionable 1-sentence lesson string capped at ``120`` characters.
  """
  grid_txt = "\n".join(f"r{i}:{row}" for i, row in enumerate(grid))
  hist_txt = "; ".join(recent_hist[-8:]) or "none"
  prompt = (
      "Failure reflection (zero spoilers; use ONLY observed telemetry).\n"
      f"level={int(level)} room=rm{int(room)} trigger={trigger}\n"
      f"grid:\n{grid_txt or 'none'}\n"
      f"recent_history: {hist_txt}\n\n"
      "Provide ONE concise, actionable 1-sentence lesson (<= 120 chars) "
      "stating what failed and what to do instead next time. "
      'Respond with JSON only: {"lesson": "<1 sentence <= 120 chars>"}'
  )
  raw_reply = ""
  if hasattr(strategist, "ask_text"):
    raw_reply, _ = strategist.ask_text(prompt)
  elif hasattr(strategist, "_chat_text"):
    res = strategist._chat_text(prompt)
    if inspect.isawaitable(res):
      res = _run_awaitable_sync(res)
    raw_reply = str(res[0] if isinstance(res, tuple) else res)
  elif hasattr(strategist, "chat"):
    resp = strategist.chat(prompt)
    if inspect.isawaitable(resp):
      resp = _run_awaitable_sync(resp)
    text_val = resp.text() if hasattr(resp, "text") else str(resp)
    if inspect.isawaitable(text_val):
      text_val = _run_awaitable_sync(text_val)
    raw_reply = str(text_val)
  else:
    raise TypeError("strategist must provide ask_text, _chat_text, or chat.")

  parsed = _extract_json(raw_reply)
  candidate = str(parsed.get("lesson", "")).strip() if parsed else raw_reply
  lesson = _normalize_lesson_text(candidate)
  if lesson:
    return lesson
  return _normalize_lesson_text(
      f"rm{int(room)} {trigger}: avoid repeating the failed action here."
  )


def _default_s1_client() -> genai.Client:
  """Builds a ``v1beta`` Gemini client from environment or repo ``.env``."""
  env_path = Path(__file__).resolve().parents[2] / ".env"
  if env_path.is_file():
    load_dotenv(dotenv_path=env_path)
  key = os.environ.get("GEMINI_API_KEY", "")
  if not key:
    raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")
  return genai.Client(api_key=key, http_options={"api_version": "v1beta"})


def _room_has_closed_gate(info: Mapping[str, Any]) -> bool:
  """Returns whether a ``SimpleFogMap`` room entry has a closed non-exit gate."""
  edge_str = str(info.get("left_edge_col", "")) + str(
      info.get("right_edge_col", "")
  )
  return "G" in edge_str or any(
      not open_flag for _, _, open_flag in info.get("non_exit_gates", ())
  )


def _detect_closed_gate_switch_milestone(
    fog: SimpleFogMap, room: int, is_new_room: bool
) -> bool:
  """Checks whether a new room completes a closed-gate + switch discovery."""
  if not is_new_room or room not in fog.rooms:
    return False
  info = fog.rooms[room]
  room_gate = _room_has_closed_gate(info)
  room_switch = bool(info.get("buttons"))
  if room_gate and room_switch:
    return True
  if room_gate and any(i.get("buttons") for i in fog.rooms.values()):
    return True
  if room_switch and any(_room_has_closed_gate(i) for i in fog.rooms.values()):
    return True
  return False


def should_invoke_system2(
    s1_confidence: float,
    s2_conf_threshold: float = DEFAULT_S2_CONF_THRESHOLD,
    pp_t: int = 0,
    rm_t: int = 0,
    max_edge_visits: int = 0,
    sword_just_picked_up: bool = False,
    new_exit_discovered: bool = False,
    closed_gate_switch_discovered: bool = False,
) -> tuple[bool, str | None]:
  """Evaluates whether slow System 2 planning should wake up for this turn.

  Args:
    s1_confidence: System 1 top choice confidence in ``[0.0, 1.0]``.
    s2_conf_threshold: Confidence threshold below which System 2 wakes up.
    pp_t: Active ping-pong cooldown turns (> 0 indicates oscillation).
    rm_t: Consecutive turns spent in the current room.
    max_edge_visits: Maximum directed-exit traversals from the current room.
    sword_just_picked_up: Whether the agent just acquired the sword.
    new_exit_discovered: Whether a new exit door room was just discovered.
    closed_gate_switch_discovered: Whether a closed gate + switch was newly seen.

  Returns:
    Tuple ``(should_wake, reason)`` where ``reason`` is one of
    ``"loop_or_stall"``, ``"milestone"``, ``"low_conf"``, or ``None``.
  """
  if pp_t > 0 or rm_t >= 6 or max_edge_visits >= 2:
    return True, "loop_or_stall"
  if (
      sword_just_picked_up
      or new_exit_discovered
      or closed_gate_switch_discovered
  ):
    return True, "milestone"
  if s1_confidence < s2_conf_threshold:
    return True, "low_conf"
  return False, None


def _build_s1_history(
    hist: Sequence[str],
    system2_directive: str,
    lessons: Sequence[Mapping[str, Any]] = (),
) -> list[str]:
  """Injects active ``lessons`` and ``system2_directive`` into ``_decide``."""
  extra: list[str] = []
  if lessons:
    snippet = " | ".join(
        f"rm{item['room']}:{item['lesson']}" for item in lessons[-3:]
    )
    extra.append(f"LESSONS: {snippet}")
  if system2_directive:
    extra.append(f"S2_DIRECTIVE: {system2_directive}")
  if not extra:
    return list(hist)
  keep = max(0, 6 - len(extra))
  tail = list(hist[-keep:]) if keep else []
  return [*tail, *extra]


def _format_s2_graph(
    fog: SimpleFogMap,
    current_room: int,
    have_sword: bool | int,
    episode_start_room: int | None = None,
    pressed: set[tuple[int, int, int]] | None = None,
) -> str:
  """Formats the discovered map graph with accurate start/exit/pressed state."""
  if episode_start_room is None and pressed is None:
    return format_discovered_graph(fog, current_room, have_sword)
  start_rm = episode_start_room if episode_start_room is not None else current_room
  pressed_set = pressed if pressed is not None else set(fog.pressed_buttons)
  target_exits = {
      r
      for r in fog.exit_rooms
      if not (len(fog.exit_rooms) > 1 and r == start_rm)
  }
  lines = [
      f"current_room={current_room} level_start_room={start_rm} "
      f"have_sword={int(bool(have_sword))}"
  ]
  for rm, info in sorted(fog.rooms.items()):
    exits = [
        f"{d}->rm{dst}"
        for d in _DIRS
        if (dst := int(info["room_links"].get(d, 0) or 0)) in fog.rooms
        and fog.open_exit_rows(rm, d)
    ]
    unpressed = [
        b for b in info.get("buttons", ()) if (rm, b[0], b[1]) not in pressed_set
    ]
    tags = [
        t
        for t, cond in (
            ("CURRENT", rm == current_room),
            ("LEVEL_START_ENTRANCE", rm == start_rm),
            ("SWORD", info.get("swords")),
            ("GUARD_ALIVE", info.get("guard_alive")),
            (f"UNPRESSED_BTN{unpressed}", unpressed),
            ("TARGET_EXIT_DOOR", rm in target_exits),
            (
                "DEAD_END",
                not exits
                and rm not in target_exits
                and not info.get("swords")
                and not unpressed,
            ),
        )
        if cond
    ]
    tag_str = f" [{','.join(tags)}]" if tags else ""
    lines.append(f"rm{rm}{tag_str}: exits=[{', '.join(exits)}]")
  hints = _landmark_hints(fog, current_room, have_sword, pressed_set, target_exits)
  lines.append(f"shortest_paths: {hints}")
  return "\n".join(lines)


def _build_s2_summary(
    fog: SimpleFogMap,
    room: int,
    have_sword: bool | int,
    trigger_reason: str,
    recent_rooms: Sequence[int],
    s1_goal: str,
    s1_conf: float,
    s1_probs: Mapping[str, float],
    goals: Mapping[str, str],
    rm_t: int = 0,
    pp_t: int = 0,
    exit_open: bool | None = None,
    episode_start_room: int | None = None,
    pressed: set[tuple[int, int, int]] | None = None,
    lessons: Sequence[Mapping[str, Any]] = (),
) -> str:
  """Formats rich graph, trail, and System 1 uncertainty context for System 2."""
  probs = s1_probs or {s1_goal: s1_conf}
  probs_str = ", ".join(
      f"{k}={v:.3f}" for k, v in sorted(probs.items(), key=lambda x: -x[1])
  )
  exit_str = "" if exit_open is None else f" exit_open={int(bool(exit_open))}"
  graph_str = _format_s2_graph(
      fog,
      room,
      have_sword,
      episode_start_room=episode_start_room,
      pressed=pressed,
  )
  lessons_block = ""
  if lessons:
    lessons_lines = "\n".join(
        f"- rm{x['room']} ({x['trigger']}): {x['lesson']}" for x in lessons
    )
    lessons_block = f"lessons_learned:\n{lessons_lines}\n"
  return (
      f"trigger={trigger_reason} room=rm{room} have_sword={int(bool(have_sword))}"
      f"{exit_str} rm_t={rm_t} pp_t={pp_t} "
      f"recent_rooms={list(recent_rooms[-8:])}\n"
      f"s1_choice={s1_goal} s1_conf={s1_conf:.3f} s1_probs=[{probs_str}]\n"
      f"legal_goals={list(goals.keys())}\n"
      f"{lessons_block}"
      f"discovered_graph:\n{graph_str}"
  )


def _format_directive(decision: GoalDecision) -> str:
  """Formats a concise 1-line System 2 directive for subsequent System 1 turns."""
  reason = " ".join(decision.reasoning.split())[:120]
  return f"{decision.goal} ({reason})" if reason else decision.goal


def _run_hybrid_turn(
    s1_proxy: _DecisionClientProxy,
    s1_model: str,
    state: Mapping[str, Any],
    goals: Mapping[str, str],
    fog: SimpleFogMap,
    hist: Sequence[str],
    rm_t: int,
    pp_t: int,
    max_edge_visits: int,
    entered_from: int | None,
    recent_rooms: Sequence[int],
    system2_directive: str,
    s2_conf_threshold: float,
    sword_just_picked_up: bool,
    new_exit_discovered: bool,
    closed_gate_switch_discovered: bool,
    s2_choose_fn: Callable[[str, Mapping[str, str]], GoalDecision],
    exit_open: bool | None = None,
    episode_start_room: int | None = None,
    lessons: Sequence[Mapping[str, Any]] = (),
    student_policy: LocalStudentPolicy | None = None,
    student_margin: float = DEFAULT_STUDENT_MARGIN,
    blocked_goals: Sequence[str] = (),
) -> HybridDecision:
  """Executes System 0 (optional), System 1, and conditional System 2."""
  if len(goals) == 1:
    only_goal = next(iter(goals))
    return HybridDecision(
        goal=only_goal,
        hud_label=f"S1: {only_goal.replace('_', ' ')}",
        used_system2=False,
        trigger_reason=None,
        s1_goal=only_goal,
        s1_confidence=1.0,
        s1_latency_ms=0.0,
        s1_calls=0,
        directive=system2_directive,
    )

  s0_lat = 0.0
  s0_margin = 0.0
  if student_policy is not None:
    s0_dec = student_policy.decide(
        state=state,
        fog=fog,
        goals=goals,
        entered_from=entered_from,
        room_turns=rm_t,
        blocked_goals=blocked_goals,
        recent_rooms=recent_rooms,
    )
    s0_lat = s0_dec.latency_ms
    s0_margin = s0_dec.margin
    in_stall_or_loop = pp_t > 0 or rm_t >= 6 or max_edge_visits >= 2
    if s0_dec.margin >= student_margin and not in_stall_or_loop:
      return HybridDecision(
          goal=s0_dec.goal,
          hud_label=f"S0: {s0_dec.goal.replace('_', ' ')}",
          used_system2=False,
          trigger_reason=None,
          s1_goal=s0_dec.goal,
          s1_confidence=s0_dec.confidence,
          s1_latency_ms=0.0,
          s1_calls=0,
          directive=system2_directive,
          used_system0=True,
          s0_calls=1,
          s0_latency_ms=s0_lat,
          s0_margin=s0_margin,
      )

  s1_proxy.last_probabilities = {}
  s1_hist = _build_s1_history(hist, system2_directive, lessons=lessons)
  s1_goal, s1_conf, s1_lat, s1_calls = _decide(
      s1_proxy,
      s1_model,
      state,
      goals,
      fog,
      s1_hist,
      rm_t,
      entered_from,
      recent_rooms,
  )
  s1_probs = dict(s1_proxy.last_probabilities) or {s1_goal: s1_conf}

  wake_s2, reason = should_invoke_system2(
      s1_confidence=s1_conf,
      s2_conf_threshold=s2_conf_threshold,
      pp_t=pp_t,
      rm_t=rm_t,
      max_edge_visits=max_edge_visits,
      sword_just_picked_up=sword_just_picked_up,
      new_exit_discovered=new_exit_discovered,
      closed_gate_switch_discovered=closed_gate_switch_discovered,
  )
  if not wake_s2 or reason is None:
    return HybridDecision(
        goal=s1_goal,
        hud_label=f"S1: {s1_goal.replace('_', ' ')}",
        used_system2=False,
        trigger_reason=None,
        s1_goal=s1_goal,
        s1_confidence=s1_conf,
        s1_latency_ms=s1_lat,
        s1_calls=s1_calls,
        directive=system2_directive,
        s0_latency_ms=s0_lat,
        s0_margin=s0_margin,
        s1_probs=s1_probs,
    )

  rm = int(state.get("drawn_room", 0) or 0)
  sw = int(bool(state.get("have_sword", 0)))
  summary = _build_s2_summary(
      fog=fog,
      room=rm,
      have_sword=sw,
      trigger_reason=reason,
      recent_rooms=recent_rooms,
      s1_goal=s1_goal,
      s1_conf=s1_conf,
      s1_probs=s1_probs,
      goals=goals,
      rm_t=rm_t,
      pp_t=pp_t,
      exit_open=exit_open,
      episode_start_room=episode_start_room,
      lessons=lessons,
  )
  s2_dec = s2_choose_fn(summary, goals)
  new_directive = _format_directive(s2_dec)
  return HybridDecision(
      goal=s2_dec.goal,
      hud_label=f"S2: {s2_dec.goal.replace('_', ' ')}",
      used_system2=True,
      trigger_reason=reason,
      s1_goal=s1_goal,
      s1_confidence=s1_conf,
      s1_latency_ms=s1_lat,
      s1_calls=s1_calls,
      s2_latency_ms=s2_dec.latency_ms,
      s2_reasoning=s2_dec.reasoning,
      directive=new_directive,
      s0_latency_ms=s0_lat,
      s0_margin=s0_margin,
      s1_probs=s1_probs,
      s2_override=s2_dec.goal != s1_goal,
  )


def run_hybrid_episode(
    bridge: Any,
    client: Any | None = None,
    s1_model: str = DEFAULT_S1_MODEL,
    s2_model: str = DEFAULT_S2_MODEL,
    s2_conf_threshold: float = DEFAULT_S2_CONF_THRESHOLD,
    max_turns: int = 180,
    video_out: str | Path = "",
    map_out: str | Path = "",
    max_steps: int | None = None,
    memory_path: str | Path = "",
    use_quicksave: bool = False,
    strategist_factory: Callable[[], AgySdkStrategist] | None = None,
    lessons_path: str | Path = "",
    telemetry_out: str | Path = "",
    enable_reflection: bool | None = None,
    trace_out: str | Path = "",
    student_weights: str | Path = "",
    student_margin: float = DEFAULT_STUDENT_MARGIN,
    student_policy: LocalStudentPolicy | None = None,
) -> dict[str, Any]:
  """Runs a closed-loop live hybrid episode with System 0 + System 1 + System 2.

  Args:
    bridge: ``PiBridgeClient`` or compatible mock bridge.
    client: Optional ``google.genai.Client`` for System 1 Decisions calls.
    s1_model: Model name for System 1 (``gemini-decision-1``).
    s2_model: Model name for System 2 (``gemini-3.5-flash-lite``).
    s2_conf_threshold: System 1 confidence threshold triggering System 2.
    max_turns: Default step budget if ``max_steps`` is omitted.
    video_out: Optional output video path.
    map_out: Optional path to write the final ``SimpleFogMap`` JSON.
    max_steps: Optional motor-step budget overriding ``max_turns``.
    memory_path: Optional persistent ``SimpleFogMap`` JSON path.
    use_quicksave: Whether to use F6/F9 quicksave recovery on death.
    strategist_factory: Optional factory returning ``AgySdkStrategist``.
    lessons_path: Optional path for persistent per-level ``LessonsNotebook``.
    telemetry_out: Optional path for atomic live stream telemetry JSON.
    enable_reflection: Optional override for failure/stall reflection.
    trace_out: Optional JSONL path for logging S1/S2 teacher decision traces.
    student_weights: Optional compact JSON weights path for System 0 student.
    student_margin: Minimum System 0 margin (top1 - top2) to skip S1/S2.
    student_policy: Optional pre-loaded ``LocalStudentPolicy`` for System 0.

  Returns:
    Episode summary dictionary with System 0, System 1, and System 2 metrics.
  """
  active_student = (
      student_policy
      if student_policy is not None
      else (LocalStudentPolicy.from_file(student_weights) if student_weights else None)
  )
  trace_logger = TraceLogger(trace_out) if trace_out else None
  s1_inner = (
      client
      if client is not None
      else (
          _LazyDecisionClient(_default_s1_client)
          if active_student is not None
          else _default_s1_client()
      )
  )
  s1_proxy = _DecisionClientProxy(s1_inner)
  strat_factory = strategist_factory or (
      lambda: AgySdkStrategist(model=s2_model)
  )
  limit = max_steps if max_steps is not None else max_turns
  ep_t0 = time.monotonic()
  st = bridge.get_state()
  start_lvl = int(st.get("level", 1))
  start_rm = int(st.get("drawn_room", 0) or 0)
  sw0 = int(bool(st.get("have_sword", 0)))
  sw1 = sw0
  fog = SimpleFogMap.load(memory_path) if memory_path else SimpleFogMap()
  notebook = LessonsNotebook(path=lessons_path)
  seen_exits: set[int] = set(fog.exit_rooms)
  checked_gate_sw_rooms: set[int] = set()
  vis: set[int] = set()
  hist: list[str] = []
  s0_lats: list[float] = []
  s1_lats: list[float] = []
  s2_lats: list[float] = []
  s0_calls = 0
  s1_turns = 0
  s1_calls = 0
  s2_calls = 0
  s2_reflections = 0
  s2_triggers: dict[str, int] = {r: 0 for r in _TRIGGER_REASONS}
  deaths = 0
  guards = 0
  motor_steps = 0
  clr = False
  p_rm: int | None = None
  p_sw: int | None = None
  p_g: Any = None
  l_lnch: Any = None
  l_walk: Any = None
  pp_rm: int | None = None
  entered_from: int | None = None
  tr: list[int] = []
  rec_rm: list[int] = []
  pp_t = 0
  rm_t = 0
  blk: dict[tuple[int, int, int], set[Any]] = {}
  blk_g: set[tuple[int, str]] = set()
  edge_visits: dict[tuple[int, int, str], int] = {}
  up_fail_counts: dict[int, int] = {}
  reflected_stalls: set[int] = set()
  system2_directive = ""
  pending_sw = False
  pending_exit = False
  pending_gate_sw = False

  def _autonomy_pct() -> float:
    total = s0_calls + s1_turns
    return round(100.0 * float(s0_calls) / float(total), 1) if total > 0 else 0.0

  def _emit_telemetry(
      state_now: Mapping[str, Any],
      used_s2: bool,
      active_goal: str,
      used_s0: bool = False,
  ) -> None:
    if not telemetry_out:
      return
    lvl_now = int(state_now.get("level", start_lvl) or start_lvl)
    lesson_lvl = start_lvl if active_goal == "LEVEL_CLEARED" else lvl_now
    controller = "S2" if used_s2 else ("S0" if used_s0 else "S1")
    _atomic_write_json(
        telemetry_out,
        {
            "level": lvl_now,
            "room": int(state_now.get("drawn_room", 0) or 0),
            "hp": int(state_now.get("hitp_curr", 0) or 0),
            "hp_max": int(state_now.get("hitp_max", 0) or 0),
            "have_sword": int(bool(state_now.get("have_sword", sw1))),
            "controller": controller,
            "goal": active_goal,
            "motor_steps": motor_steps,
            "deaths": deaths,
            "s0_calls": s0_calls,
            "s1_calls": s1_calls,
            "s2_calls": s2_calls,
            "local_autonomy_pct": _autonomy_pct(),
            "lessons": notebook.for_level(lesson_lvl, limit=6),
            "discovered_map": fog.to_dict(),
        },
    )

  def _can_qs(s: Mapping[str, Any]) -> bool:
    k = s.get("kid", {})
    g = s.get("grid", ())
    return (
        bool(k.get("alive", True))
        and int(k.get("action", 0) or 0) == 0
        and int(k.get("fall_y", 0) or 0) == 0
        and k.get("sword") != 2
        and isinstance(k.get("row"), int)
        and isinstance(k.get("col"), int)
        and 0 <= k["row"] < len(g)
        and 0 <= k["col"] < len(str(g[k["row"]]))
        and str(g[k["row"]])[k["col"]] not in ("_", "s", "L")
    )

  qs_saved, qs_key, qs_rm, qs_deaths = False, None, None, 0

  def _qs(tag: Any, rm_now: int | None = None) -> None:
    nonlocal qs_saved, qs_key, qs_rm, qs_deaths
    bridge.send_events([
        {"key": "F6", "down": True},
        {"sleep": 0.10},
        {"key": "F6", "down": False},
    ])
    time.sleep(0.35)
    qs_saved, qs_key, qs_deaths = True, tag, 0
    if rm_now is not None:
      qs_rm = rm_now

  def _recover(died_rm: int, died_st: Mapping[str, Any]) -> None:
    nonlocal st, deaths, l_lnch, l_walk, pp_rm, p_rm, entered_from, pp_t
    nonlocal qs_saved, qs_key, qs_rm, qs_deaths, s2_reflections
    deaths += 1
    fog.observe(died_st, died=True)
    blk.clear()
    blk_g.clear()
    edge_visits.clear()
    up_fail_counts.clear()
    reflected_stalls.clear()
    if enable_reflection is not False:
      died_lvl = int(died_st.get("level", start_lvl) or start_lvl)
      try:
        lesson = reflect_on_failure(
            s2_session,
            died_lvl,
            died_rm,
            hist[-8:],
            died_st.get("grid", ()),
            "death",
        )
        notebook.add(died_lvl, died_rm, "death", lesson)
        s2_reflections += 1
      except Exception as exc:  # pylint: disable=broad-except
        logging.warning("Death reflection failed: %s", exc)
    g = died_st.get("guard", {})
    dk = died_st.get("kid", {})
    if (
        l_lnch
        and l_lnch[1] == 2
        and l_lnch[2].startswith("safe_hang_drop")
        and not (
            _guard_live(g)
            and int(g.get("room", 0) or 0) == died_rm
            and g.get("row") == dk.get("row")
        )
    ):
      fog.fatal_pits.add(l_lnch)
    if memory_path:
      fog.save(memory_path)
    l_lnch = l_walk = pp_rm = p_rm = entered_from = None
    pp_t = 0
    tr.clear()
    rec_rm.clear()
    _emit_telemetry(died_st, False, "DIED")
    time.sleep(1.2)
    if use_quicksave and qs_saved and qs_deaths < 1:
      qs_deaths += 1
      bridge.send_events([
          {"key": "F9", "down": True},
          {"sleep": 0.10},
          {"key": "F9", "down": False},
      ])
      time.sleep(0.90)
      st = bridge.get_state()
      fog.blocked_exits.clear()
      qs_rm = int(st.get("drawn_room", 0) or 0)
      hist.append(f"rm{died_rm}:died_quickload")
    else:
      bridge.send_macro("restart_level")
      time.sleep(0.8)
      st = bridge.get_state()
      fog.reset_dynamic_state()
      qs_saved, qs_key, qs_rm, qs_deaths = False, None, None, 0
      hist.append(f"rm{died_rm}:died")

  class _EpisodeTraceScope:
    def __enter__(self) -> None:
      return None

    def __exit__(self, *exc: Any) -> None:
      if trace_logger is not None:
        trace_logger.flush_episode(cleared=clr)

  with (
      _EpisodeTraceScope(),
      (tempfile.TemporaryDirectory() if video_out else nullcontext()) as td,
      (
          BackgroundFrameRecorder(
              getattr(bridge, "base_url", "http://192.168.86.57:8765"), td
          )
          if video_out
          else nullcontext()
      ) as rec,
      _SyncStrategistSession(strat_factory) as s2_session,
  ):
    while motor_steps < limit and not clr:
      st = _settle_fall(bridge, st)
      sw1 = int(bool(st.get("have_sword", sw1)))
      rm = int(st.get("drawn_room", 0) or 0)
      kid = st.get("kid", {})
      clr = int(st.get("level", start_lvl)) > start_lvl
      if clr:
        break
      if not kid.get("alive", True):
        _recover(rm, st)
        continue
      orig_goals = available_goals(st, fog)
      if not orig_goals:
        fog.blocked_exits.difference_update(
            {x for x in fog.blocked_exits if x[0] == rm}
        )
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
        if not st.get("kid", {}).get("alive", True) or not available_goals(
            st, fog
        ):
          _recover(rm_now, st)
        continue
      if use_quicksave and rm > 0 and rm != qs_rm and _can_qs(st):
        _qs(("room", rm), rm)
      is_new = rm > 0 and rm not in vis
      sw_chg = p_sw is not None and sw1 != p_sw
      if p_sw is not None and p_sw == 0 and sw1 == 1:
        pending_sw = True
      entered_from = (
          None
          if sw_chg
          else (p_rm if p_rm is not None and rm != p_rm else entered_from)
      )
      if rm > 0:
        vis.add(rm)
        if not rec_rm or rec_rm[-1] != rm:
          rec_rm.append(rm)
      if sw_chg or is_new:
        tr = [rm] if rm > 0 else []
        pp_t, pp_rm = 0, None
        edge_visits.clear()
      elif rm > 0 and (not tr or rm != tr[-1]):
        tr.append(rm)
        if (
            len(tr) >= 4
            and tr[-4] == tr[-2]
            and tr[-3] == tr[-1]
            and tr[-4] != tr[-3]
        ):
          pp_t, pp_rm = 4, rm
          cycle_dirs = {
              d
              for d in _DIRS
              if int(st.get("room_links", {}).get(d, 0) or 0) == tr[-2]
          }
          cycle_goals = {f"GO_{d.upper()}" for d in cycle_dirs}
          if cycle_dirs and any(g not in cycle_goals for g in orig_goals):
            kid_row = int(kid.get("row", 0))
            for d in cycle_dirs:
              fog.blocked_exits.add((rm, kid_row, d))
            orig_goals = available_goals(st, fog) or orig_goals
          elif (
              cycle_dirs
              and all(g in cycle_goals for g in orig_goals)
              and any(x[0] == rm for x in fog.blocked_exits)
          ):
            fog.blocked_exits.difference_update(
                {x for x in fog.blocked_exits if x[0] == rm}
            )
            for k_ev in [k for k in edge_visits if k[0] == rm]:
              edge_visits.pop(k_ev, None)
            orig_goals = available_goals(st, fog) or orig_goals
        elif pp_rm is not None and rm != pp_rm:
          pp_t, pp_rm = 0, None

      fog.observe(st)
      new_exit_rooms = set(fog.exit_rooms) - seen_exits
      if new_exit_rooms:
        seen_exits.update(new_exit_rooms)
        pending_exit = True
      if rm > 0 and rm not in checked_gate_sw_rooms:
        checked_gate_sw_rooms.add(rm)
        if _detect_closed_gate_switch_milestone(fog, rm, is_new_room=True):
          pending_gate_sw = True

      gsig = _gsig(st)
      if p_g is not None and gsig != p_g and rm == p_rm:
        fog.blocked_exits.difference_update(
            {x for x in fog.blocked_exits if x[0] == rm}
        )
        blk.clear()
        blk_g.clear()
      if (
          rm != p_rm
          and fog.pressed_buttons
          and not _tiles(st, "B")
          and (
              "G"
              in str(st.get("left_edge_col", ""))
              + str(st.get("right_edge_col", ""))
              or any(
                  g.get("type") != "exit_door" and not g.get("is_open")
                  for g in st.get("gates", [])
              )
          )
          and any(b[0] != rm for b in fog.pressed_buttons)
      ):
        fog.pressed_buttons.difference_update(
            {b for b in fog.pressed_buttons if b[0] != rm}
        )
      rm_t = rm_t + 1 if rm == p_rm else 1
      p_rm, p_sw, p_g = rm, sw1, gsig
      pos = (rm, int(kid.get("row", 0)), int(kid.get("col", 0)))
      kid_row = pos[1]
      room_max_ev = max(
          (cnt for (erm, _, _), cnt in edge_visits.items() if erm == rm),
          default=0,
      )
      for (erm, erow, ed), cnt in list(edge_visits.items()):
        if erm == rm and cnt >= 2 and (rm, erow, ed) not in fog.blocked_exits:
          fog.blocked_exits.add((rm, erow, ed))
          if nxt_orig := available_goals(st, fog):
            orig_goals = nxt_orig
          else:
            fog.blocked_exits.discard((rm, erow, ed))
      goals = (
          {
              g: d
              for g, d in orig_goals.items()
              if (rm, g) not in blk_g
              and (
                  lambda sk, kw: (sk, tuple(sorted(kw.items())))
                  not in blk.get(pos, ())
              )(*next_step(st, g, fog))
          }
          if (pos in blk or any(x[0] == rm for x in blk_g))
          else orig_goals
      )
      if not goals:
        blk.pop(pos, None)
        blk_g.difference_update({x for x in blk_g if x[0] == rm})
        goals = orig_goals
      rep_exits = {
          g
          for g in goals
          if g.startswith("GO_")
          and (ed := g[3:].lower()) in _DIRS
          and edge_visits.get((rm, kid_row, ed), 0) >= 2
      }
      if rep_exits and len(goals) > len(rep_exits):
        goals = {k: v for k, v in goals.items() if k not in rep_exits}
      goals = _apply_uturn_mask(goals, st, fog, entered_from)
      if pp_t > 0 and len(tr) >= 2 and rm == tr[-1]:
        pp_u = {
            f"GO_{d.upper()}"
            for d in _DIRS
            if int(st.get("room_links", {}).get(d, 0) or 0) == tr[-2]
        }
        goals = (
            {k: v for k, v in goals.items() if k not in pp_u}
            or {k: v for k, v in orig_goals.items() if k not in pp_u}
            or goals
        )

      cur_lvl = int(st.get("level", start_lvl) or start_lvl)
      if p_rm is not None and rm != p_rm:
        reflected_stalls.discard(p_rm)
      active_lessons = notebook.for_level(cur_lvl, limit=6)
      blocked_goals_rm = tuple(
          sorted(g for (brm, g) in blk_g if brm == rm)
      )
      dec = _run_hybrid_turn(
          s1_proxy=s1_proxy,
          s1_model=s1_model,
          state=st,
          goals=goals,
          fog=fog,
          hist=hist,
          rm_t=rm_t,
          pp_t=pp_t,
          max_edge_visits=room_max_ev,
          entered_from=entered_from,
          recent_rooms=rec_rm,
          system2_directive=system2_directive,
          s2_conf_threshold=s2_conf_threshold,
          sword_just_picked_up=pending_sw,
          new_exit_discovered=pending_exit,
          closed_gate_switch_discovered=pending_gate_sw,
          s2_choose_fn=s2_session.choose_next_goal,
          episode_start_room=start_rm or None,
          lessons=active_lessons,
          student_policy=active_student,
          student_margin=student_margin,
          blocked_goals=blocked_goals_rm,
      )
      if len(goals) > 1:
        pending_sw = False
        pending_exit = False
        pending_gate_sw = False
      if dec.used_system0:
        s0_calls += dec.s0_calls
        s0_lats.append(dec.s0_latency_ms)
      elif len(goals) > 1:
        s1_turns += 1
      if dec.s1_calls:
        s1_calls += dec.s1_calls
        s1_lats.append(dec.s1_latency_ms)
      if trace_logger is not None and len(goals) > 1 and not dec.used_system0:
        if dec.used_system2:
          tr_source = "S2"
          if len(goals) == 1:
            tr_probs = {dec.goal: 1.0}
          else:
            off_prob = 0.05 / float(len(goals) - 1)
            tr_probs = {
                g: (0.95 if g == dec.goal else off_prob) for g in goals
            }
        else:
          tr_source = "S1"
          raw_p = dec.s1_probs or {dec.goal: dec.s1_confidence}
          legal_p = {g: max(0.0, float(raw_p.get(g, 0.0))) for g in goals}
          p_sum = sum(legal_p.values())
          tr_probs = (
              {g: v / p_sum for g, v in legal_p.items()}
              if p_sum > 0.0
              else {g: (1.0 if g == dec.goal else 0.0) for g in goals}
          )
        trace_logger.buffer_step(
            level=cur_lvl,
            room=rm,
            grid_tensor=extract_grid_tensor(st),
            candidate_features=extract_candidate_features(
                state=st,
                fog=fog,
                goals=goals,
                entered_from=entered_from,
                room_turns=rm_t,
                blocked_goals=blocked_goals_rm,
                recent_rooms=rec_rm,
            ),
            teacher_choice=dec.goal,
            teacher_probs=tr_probs,
            source=tr_source,
            s2_override=dec.s2_override,
        )
      if dec.used_system2:
        s2_calls += 1
        s2_lats.append(dec.s2_latency_ms)
        if dec.trigger_reason in s2_triggers:
          s2_triggers[dec.trigger_reason] += 1
        system2_directive = dec.directive
        should_reflect_stall = (
            dec.trigger_reason == "loop_or_stall"
            and enable_reflection is not False
            and rm not in reflected_stalls
            and (
                enable_reflection is True
                or bool(lessons_path)
                or rm_t >= 6
                or pp_t > 0
            )
        )
        if should_reflect_stall:
          reflected_stalls.add(rm)
          try:
            lesson = reflect_on_failure(
                s2_session,
                cur_lvl,
                rm,
                hist[-8:],
                st.get("grid", ()),
                "loop_or_stall",
            )
            notebook.add(cur_lvl, rm, "loop_or_stall", lesson)
            s2_reflections += 1
          except Exception as exc:  # pylint: disable=broad-except
            logging.warning("Stall reflection failed: %s", exc)
      if rec is not None:
        rec.set_hud(dec.hud_label)
      _emit_telemetry(st, dec.used_system2, dec.goal, used_s0=dec.used_system0)

      goal = dec.goal
      commit_rm, commit_sw, noop_streak = rm, sw1, 0
      for step_i in range(min(12, limit - motor_steps)):
        if step_i > 0:
          st = _settle_fall(bridge, st)
          clr = int(st.get("level", start_lvl)) > start_lvl
          if (
              clr
              or not st.get("kid", {}).get("alive", True)
              or int(st.get("drawn_room", 0) or 0) != commit_rm
              or int(bool(st.get("have_sword", sw1))) != commit_sw
          ):
            break
          fog.observe(st)
          gsig = _gsig(st)
          if p_g is not None and gsig != p_g:
            fog.blocked_exits.difference_update(
                {x for x in fog.blocked_exits if x[0] == commit_rm}
            )
            blk.clear()
            blk_g.clear()
          p_g = gsig
          cg = available_goals(st, fog)
          if (goal != "FLEE_GUARD" and "FLEE_GUARD" in cg) or goal not in cg:
            break
        ck = st.get("kid", {})
        pos = (commit_rm, int(ck.get("row", 0)), int(ck.get("col", 0)))
        pre_x = int(ck.get("x", 0))
        skill, kw = next_step(st, goal, fog)
        if step_i > 0 and (skill, tuple(sorted(kw.items()))) in blk.get(
            pos, ()
        ):
          blk_g.add((commit_rm, goal))
          break
        l_lnch = (
            commit_rm,
            pos[1],
            f"{skill}_{kw['dir']}" if "dir" in kw else skill,
        )
        wc = (
            kw.get("col")
            if skill == "walk_to" and kw.get("col") not in (-1, 10)
            else None
        )
        if (
            use_quicksave
            and skill == "fight_guard"
            and qs_key != ("fight", commit_rm, pos[1])
            and _can_qs(st)
        ):
          _qs(("fight", commit_rm, pos[1]))
        if (
            wc is not None
            and l_walk == (commit_rm, pos[1], int(wc))
            and abs(int(wc) - pos[2]) == 1
        ):
          wd, mac = (
              ("L", "step_left") if int(wc) < pos[2] else ("R", "step_right")
          )
          if ck.get("dir") != wd:
            bridge.send_macro(mac)
            time.sleep(0.35)
          res = bridge.send_macro(mac)
          time.sleep(0.35)
          status = (
              f"macro:{res.get('status', 'ok')}"
              if isinstance(res, Mapping)
              else "macro:step"
          )
          rm_chg = bool(isinstance(res, Mapping) and res.get("room_changed"))
          l_walk = None
        else:
          status, rm_chg = _exec_step(bridge, skill, kw, st, fog)
          l_walk = (commit_rm, pos[1], int(wc)) if wc is not None else None
        motor_steps += 1
        guards += int(status == "ok:guard_defeated")
        logging.info(
            "Step %d [%s] (s0=%d s1=%d s2=%d) rm=%d c=%d r=%d -> %s/%s (%.3f) => %s",
            motor_steps,
            "S2" if dec.used_system2 else ("S0" if dec.used_system0 else "S1"),
            s0_calls,
            s1_calls,
            s2_calls,
            commit_rm,
            pos[2],
            pos[1],
            goal,
            skill,
            dec.s1_confidence,
            status,
        )
        ed = "left" if (kw.get("col") == -1 or pos[2] == 0) else "right"
        es = str(st.get(f"{ed}_edge_col", ""))
        if (
            status == "stopped:wall_blocked"
            and skill == "walk_to"
            and kw.get("col") in (-1, 10)
            and (not es or (pos[1] < len(es) and es[pos[1]] in ("G", "W")))
        ) or (
            status == "failed:no_climbable_ledge"
            and skill == "climb_ledge"
            and pos[2] in (0, 9)
            and (
                (pos[2] == 0 and kw.get("dir") == "L")
                or (pos[2] == 9 and kw.get("dir") == "R")
            )
        ):
          fog.blocked_exits.add((commit_rm, pos[1], ed))
          fog.pressed_buttons.difference_update(
              {b for b in fog.pressed_buttons if b[0] == commit_rm}
          )
          fog.noop_buttons.difference_update(
              {b for b in fog.noop_buttons if b[0] == commit_rm}
          )
        elif (
            goal == "GO_UP"
            and skill == "climb_ledge"
            and failed
            and pos[1] == 0
        ):
          up_fail_counts[commit_rm] = up_fail_counts.get(commit_rm, 0) + 1
          if up_fail_counts[commit_rm] >= 3:
            fog.blocked_exits.add((commit_rm, 0, "up"))
            if available_goals(st, fog):
              blk_g.add((commit_rm, "GO_UP"))
            else:
              fog.blocked_exits.discard((commit_rm, 0, "up"))

        post = bridge.get_state()
        grid = st.get("grid", [])
        if (
            skill == "walk_to"
            and isinstance(kw.get("col"), int)
            and int(post.get("drawn_room", commit_rm) or commit_rm)
            == commit_rm
            and int(post.get("kid", {}).get("row", 0)) == pos[1]
            and pos[1] < len(grid)
            and 0 <= kw["col"] < 10
            and str(grid[pos[1]])[kw["col"]] == "L"
        ):
          time.sleep(0.6)
          post = bridge.get_state()
        if int(post.get("level", start_lvl)) <= start_lvl and (
            rm_chg
            or int(post.get("drawn_room", commit_rm) or commit_rm) != commit_rm
        ):
          time.sleep(0.18)
          post = bridge.get_state()
        if (
            goal == "PICKUP_SWORD"
            and not int(post.get("have_sword", sw1))
            and _tiles(st, "S")
            and not _tiles(post, "S")
        ):
          time.sleep(1.6)
          post = bridge.get_state()
        if int(post.get("level", start_lvl)) > start_lvl:
          sw1 = int(bool(post.get("have_sword", sw1)))
          clr = True
          st = post
          _emit_telemetry(
              st, dec.used_system2, "LEVEL_CLEARED", used_s0=dec.used_system0
          )
          break

        sw1 = int(bool(post.get("have_sword", sw1)))
        pk = post.get("kid", {})
        ppos = (
            int(post.get("drawn_room", commit_rm) or commit_rm),
            int(pk.get("row", 0)),
            int(pk.get("col", 0)),
        )
        entered_new = ppos[0] > 0 and ppos[0] not in vis
        if ppos[0] > 0:
          vis.add(ppos[0])
        on_btn = (
            ppos[0] == commit_rm
            and 0 <= ppos[1] < len(grid)
            and 0 <= ppos[2] < len(str(grid[ppos[1]]))
            and str(grid[ppos[1]])[ppos[2]] == "B"
        )
        act_lbl = (
            f"approach_{goal}"
            if skill == "walk_to"
            and (
                (goal == "PRESS_BUTTON" and not on_btn)
                or goal in ("PICKUP_SWORD", "ENTER_EXIT_DOOR")
            )
            else goal
        )
        hist.append(f"rm{commit_rm} c{pos[2]}r{pos[1]}:{act_lbl}:{skill}->{status}")
        low = status.lower()
        failed = low.startswith(("failed:", "timeout", "skipped:")) or any(
            t in low
            for t in (
                "climbed=false",
                "max_retries",
                "wall_blocked",
                "did_not_drop",
                "timeout",
            )
        )
        noop = (
            failed
            or (skill == "fight_guard" and status == "stopped:pit_in_front")
            or (
                skill
                not in (
                    "walk_to",
                    "fight_guard",
                    "pickup",
                    "enter_exit_door",
                    "drink_potion",
                )
                and ppos == pos
            )
            or (
                skill not in ("fight_guard", "pickup", "drink_potion")
                and abs(int(pk.get("x", 0)) - pre_x) <= 4
                and ppos == pos
            )
        )
        pre_o = {
            (g.get("row"), g.get("col"))
            for g in st.get("gates", [])
            if g.get("is_open")
        }
        opened_any = any(
            g.get("is_open") and (g.get("row"), g.get("col")) not in pre_o
            for g in post.get("gates", [])
        ) or any(
            b == "G" and a != "G"
            for ek in ("left_edge_col", "right_edge_col")
            for b, a in zip(str(st.get(ek, "")), str(post.get(ek, "")))
        )
        guard_defeated = status == "ok:guard_defeated" or (
            _guard_live(st.get("guard", {}))
            and not _guard_live(post.get("guard", {}))
        )
        drank_potion = (
            (skill == "drink_potion" and not failed)
            or int(post.get("hitp_curr", 0) or 0)
            > int(st.get("hitp_curr", 0) or 0)
            or int(post.get("hitp_max", 0) or 0)
            > int(st.get("hitp_max", 0) or 0)
        )
        new_gate_opened = (
            opened_any
            and (commit_rm, ppos[1], ppos[2]) not in fog.pressed_buttons
        )
        if (
            entered_new
            or sw1 != commit_sw
            or guard_defeated
            or drank_potion
            or new_gate_opened
        ):
          edge_visits.clear()
        elif ppos[0] != commit_rm and ppos[0] > 0 and pk.get("alive", True):
          links = st.get("room_links", {})
          exit_dir = (
              goal[3:].lower()
              if (
                  goal.startswith("GO_")
                  and goal[3:].lower() in _DIRS
                  and int(links.get(goal[3:].lower(), 0) or 0) in (0, ppos[0])
              )
              else next(
                  (d for d in _DIRS if int(links.get(d, 0) or 0) == ppos[0]),
                  "",
              )
          )
          if exit_dir:
            edge_visits[(commit_rm, pos[1], exit_dir)] = (
                edge_visits.get((commit_rm, pos[1], exit_dir), 0) + 1
            )
        if goal == "PRESS_BUTTON" and on_btn and (not failed or ppos != pos):
          pg = post.get("gates", [])
          ex_g = [g for g in pg if g.get("type") == "exit_door"]
          in_cl = any(
              not g.get("is_open") for g in pg if g.get("type") != "exit_door"
          ) or (bool(ex_g) and not any(g.get("is_open") for g in ex_g))
          fog.record_button_pressed(
              commit_rm,
              ppos[1],
              ppos[2],
              opened_gate=opened_any
              or (status != "reached:already_at_col" and not in_cl),
          )
          if opened_any or status != "reached:already_at_col":
            fog.blocked_exits.clear()
          if status == "reached:already_at_col":
            blk.setdefault(pos, set()).add(
                (skill, tuple(sorted(kw.items())))
            )
          else:
            blk.clear()
          st = post
          _emit_telemetry(
              st, dec.used_system2, goal, used_s0=dec.used_system0
          )
          break
        if ppos[0] != commit_rm and not failed:
          blk.clear()
          blk_g.clear()
        elif noop:
          blk.setdefault(pos, set()).add((skill, tuple(sorted(kw.items()))))
        noop_streak = noop_streak + 1 if noop else 0
        st = post
        _emit_telemetry(
            st, dec.used_system2, goal, used_s0=dec.used_system0
        )
        if (
            not pk.get("alive", True)
            or ppos[0] != commit_rm
            or sw1 != commit_sw
            or (commit_rm, goal) in blk_g
            or status == "ok:guard_defeated"
            or (goal == "FIGHT_GUARD" and not _guard_live(post.get("guard", {})))
            or noop_streak >= 2
        ):
          break
      if pp_t > 0:
        pp_t -= 1
        if pp_t == 0:
          tr = [rm] if rm > 0 else []
          pp_rm = None
    if video_out and rec is not None:
      finalize_video(rec, td, video_out, cleared=clr)

  if memory_path:
    fog.save(memory_path)
  if map_out:
    fog.save(map_out)
  return {
      "s1_model": s1_model,
      "s2_model": s2_model,
      "s2_conf_threshold": s2_conf_threshold,
      "start_level": start_lvl,
      "have_sword_start": sw0,
      "have_sword_end": sw1,
      "motor_steps": motor_steps,
      "s0_calls": s0_calls,
      "s1_calls": s1_calls,
      "s2_calls": s2_calls,
      "local_autonomy_pct": _autonomy_pct(),
      "s2_reflections": s2_reflections,
      "s0_p50_ms": round(_pct(s0_lats, 50.0), 3),
      "s0_p95_ms": round(_pct(s0_lats, 95.0), 3),
      "s1_p50_ms": round(_pct(s1_lats, 50.0), 1),
      "s1_p95_ms": round(_pct(s1_lats, 95.0), 1),
      "s2_p50_ms": round(_pct(s2_lats, 50.0), 1),
      "s2_p95_ms": round(_pct(s2_lats, 95.0), 1),
      "s2_triggers": s2_triggers,
      "visited_rooms": sorted(vis or fog.rooms),
      "guards_defeated": guards,
      "deaths": deaths,
      "cleared": clr,
      "wall_sec": round(time.monotonic() - ep_t0, 2),
      "system2_directive": system2_directive,
      "lessons": notebook.for_level(start_lvl),
  }


def _sim_state_for_room(
    fog: SimpleFogMap,
    room: int,
    have_sword: bool,
    guard_alive: Mapping[int, bool],
    exit_open: bool,
    kid_row: int,
) -> dict[str, Any]:
  """Builds a synthetic SDLPoP ``/state`` payload from a ``SimpleFogMap`` room."""
  info = fog.rooms[room]
  grid = [str(r) for r in info.get("grid", ())]
  gates: list[dict[str, Any]] = [
      {"row": int(r), "col": int(c), "type": "exit_door", "is_open": bool(exit_open or o)}
      for r, c, o in info.get("exit_doors", ())
  ] + [
      {"row": int(r), "col": int(c), "type": "gate", "is_open": bool(o)}
      for r, c, o in info.get("non_exit_gates", ())
  ]
  grc = info.get("guard_rc") or (kid_row, 5)
  guard = (
      {
          "room": room,
          "row": int(grc[0]) if grc[0] is not None else kid_row,
          "col": int(grc[1]) if grc[1] is not None else 5,
          "hp": 3,
          "alive": True,
      }
      if guard_alive.get(room)
      else {"room": 0, "row": 0, "col": 0, "hp": 0, "alive": False}
  )
  return {
      "ok": True,
      "drawn_room": room,
      "have_sword": int(have_sword),
      "hitp_curr": 3,
      "kid": {"room": room, "row": kid_row, "col": 4, "alive": True},
      "guard": guard,
      "room_links": dict(info.get("room_links", {})),
      "left_edge_col": str(info.get("left_edge_col", "")),
      "right_edge_col": str(info.get("right_edge_col", "")),
      "above_bottom_row": str(info.get("above_bottom_row", "")),
      "below_top_row": str(info.get("below_top_row", "")),
      "grid": grid,
      "grid_overlay": grid,
      "gates": gates,
  }


def _next_sim_row(
    fog: SimpleFogMap, prev_room: int, next_room: int, move_dir: str, cur_row: int
) -> int:
  """Infers landing row in ``next_room`` for an offline simulator move."""
  if move_dir == "up":
    return 2
  if move_dir == "down":
    return 0
  if cur_row in fog.open_exit_rows(prev_room, move_dir):
    return cur_row
  rows = fog.open_exit_rows(prev_room, move_dir)
  return rows[0] if rows else 1


async def _simulate_hybrid_known_map_async(
    map_path: str | Path,
    start_room: int = 5,
    start_have_sword: bool | int = 1,
    max_moves: int = 60,
    s1_model: str = DEFAULT_S1_MODEL,
    s2_model: str = DEFAULT_S2_MODEL,
    s2_conf_threshold: float = DEFAULT_S2_CONF_THRESHOLD,
    s1_client: Any | None = None,
    strategist_factory: Callable[[], AgySdkStrategist] | None = None,
) -> dict[str, Any]:
  """Runs an offline hybrid known-map simulation using live System 1 + System 2."""
  fog = SimpleFogMap.load(map_path)
  if start_room not in fog.rooms:
    raise ValueError(f"start_room={start_room} not in map {map_path}")
  s1_proxy = _DecisionClientProxy(
      s1_client if s1_client is not None else _default_s1_client()
  )
  strat_factory = strategist_factory or (
      lambda: AgySdkStrategist(model=s2_model)
  )

  room = start_room
  have_sword = bool(start_have_sword)
  swords = {rm: list(info.get("swords", ())) for rm, info in fog.rooms.items()}
  guard_alive = {
      rm: bool(info.get("guard_alive")) for rm, info in fog.rooms.items()
  }
  target_exits = {
      r
      for r in fog.exit_rooms
      if not (len(fog.exit_rooms) > 1 and r == start_room)
  }
  switch_rooms = _exit_switch_rooms(fog, target_exits)
  exit_open = not switch_rooms
  pressed: set[tuple[int, int, int]] = set()
  vis: set[int] = set()
  seen_exits: set[int] = set()
  rec_rm: list[int] = []
  tr: list[int] = []
  p_rm: int | None = None
  p_sw: int | None = None
  entered_from: int | None = None
  pp_t = 0
  pp_rm: int | None = None
  rm_t = 0
  kid_row = 1
  edge_visits: dict[tuple[int, str], int] = {}
  hist: list[str] = []
  system2_directive = ""
  s1_lats: list[float] = []
  s2_lats: list[float] = []
  s1_calls = 0
  s2_calls = 0
  s2_triggers: dict[str, int] = {r: 0 for r in _TRIGGER_REASONS}
  trajectory: list[dict[str, Any]] = []
  seen_states = {
      (
          room,
          have_sword,
          exit_open,
          frozenset(pressed),
          frozenset(k for k, v in guard_alive.items() if v),
      )
  }
  loops = 0
  cleared = False
  pending_sw = False
  pending_exit = False
  pending_gate_sw = False

  async with strat_factory() as strategist:
    for move_idx in range(1, max_moves + 1):
      is_new = room not in vis
      sw_now = int(have_sword)
      sw_chg = p_sw is not None and sw_now != p_sw
      if p_sw is not None and p_sw == 0 and sw_now == 1:
        pending_sw = True
      if is_new and room in target_exits and room not in seen_exits:
        seen_exits.add(room)
        pending_exit = True
      if _detect_closed_gate_switch_milestone(fog, room, is_new):
        pending_gate_sw = True

      vis.add(room)
      fog.visit_counts[room] = fog.visit_counts.get(room, 0) + 1
      if not rec_rm or rec_rm[-1] != room:
        rec_rm.append(room)
      entered_from = (
          None
          if sw_chg
          else (p_rm if p_rm is not None and room != p_rm else entered_from)
      )
      if sw_chg or is_new:
        tr = [room]
        pp_t, pp_rm = 0, None
        edge_visits.clear()
      elif not tr or room != tr[-1]:
        tr.append(room)
        if (
            len(tr) >= 4
            and tr[-4] == tr[-2]
            and tr[-3] == tr[-1]
            and tr[-4] != tr[-3]
        ):
          pp_t, pp_rm = 4, room
        elif pp_rm is not None and room != pp_rm:
          pp_t, pp_rm = 0, None
      rm_t = rm_t + 1 if room == p_rm else 1
      p_rm, p_sw = room, sw_now

      orig_goals = _sim_goals(
          fog, room, have_sword, swords, guard_alive, pressed, target_exits, exit_open
      )
      if not orig_goals:
        break
      sim_state = _sim_state_for_room(
          fog, room, have_sword, guard_alive, exit_open, kid_row
      )
      goals = dict(orig_goals)
      room_max_ev = max(
          (cnt for (erm, _), cnt in edge_visits.items() if erm == room),
          default=0,
      )
      rep_exits = {
          g
          for g in goals
          if g.startswith("GO_")
          and edge_visits.get((room, g[3:].lower()), 0) >= 2
      }
      if rep_exits and len(goals) > len(rep_exits):
        goals = {k: v for k, v in goals.items() if k not in rep_exits}
      goals = _apply_uturn_mask(goals, sim_state, fog, entered_from)
      if pp_t > 0 and len(tr) >= 2 and room == tr[-1]:
        pp_u = {
            f"GO_{d.upper()}"
            for d in _DIRS
            if int(fog.rooms[room]["room_links"].get(d, 0) or 0) == tr[-2]
        }
        goals = (
            {k: v for k, v in goals.items() if k not in pp_u}
            or {k: v for k, v in orig_goals.items() if k not in pp_u}
            or goals
        )

      if len(goals) == 1:
        only_goal = next(iter(goals))
        dec = HybridDecision(
            goal=only_goal,
            hud_label=f"S1: {only_goal.replace('_', ' ')}",
            used_system2=False,
            trigger_reason=None,
            s1_goal=only_goal,
            s1_confidence=1.0,
            s1_latency_ms=0.0,
            s1_calls=0,
            directive=system2_directive,
        )
      else:
        s1_proxy.last_probabilities = {}
        s1_hist = _build_s1_history(hist, system2_directive)
        s1_goal, s1_conf, s1_lat, s1_call_cnt = await asyncio.to_thread(
            _decide,
            s1_proxy,
            s1_model,
            sim_state,
            goals,
            fog,
            s1_hist,
            rm_t,
            entered_from,
            rec_rm,
        )
        s1_probs = dict(s1_proxy.last_probabilities) or {s1_goal: s1_conf}
        wake_s2, reason = should_invoke_system2(
            s1_confidence=s1_conf,
            s2_conf_threshold=s2_conf_threshold,
            pp_t=pp_t,
            rm_t=rm_t,
            max_edge_visits=room_max_ev,
            sword_just_picked_up=pending_sw,
            new_exit_discovered=pending_exit,
            closed_gate_switch_discovered=pending_gate_sw,
        )
        pending_sw = False
        pending_exit = False
        pending_gate_sw = False
        if wake_s2 and reason is not None:
          summary = _build_s2_summary(
              fog=fog,
              room=room,
              have_sword=have_sword,
              trigger_reason=reason,
              recent_rooms=rec_rm,
              s1_goal=s1_goal,
              s1_conf=s1_conf,
              s1_probs=s1_probs,
              goals=goals,
              rm_t=rm_t,
              pp_t=pp_t,
              exit_open=exit_open,
              episode_start_room=start_room,
              pressed=pressed,
          )
          s2_dec = await strategist.choose_next_goal(summary, goals)
          system2_directive = _format_directive(s2_dec)
          dec = HybridDecision(
              goal=s2_dec.goal,
              hud_label=f"S2: {s2_dec.goal.replace('_', ' ')}",
              used_system2=True,
              trigger_reason=reason,
              s1_goal=s1_goal,
              s1_confidence=s1_conf,
              s1_latency_ms=s1_lat,
              s1_calls=s1_call_cnt,
              s2_latency_ms=s2_dec.latency_ms,
              s2_reasoning=s2_dec.reasoning,
              directive=system2_directive,
          )
        else:
          dec = HybridDecision(
              goal=s1_goal,
              hud_label=f"S1: {s1_goal.replace('_', ' ')}",
              used_system2=False,
              trigger_reason=None,
              s1_goal=s1_goal,
              s1_confidence=s1_conf,
              s1_latency_ms=s1_lat,
              s1_calls=s1_call_cnt,
              directive=system2_directive,
          )

      if dec.s1_calls:
        s1_calls += dec.s1_calls
        s1_lats.append(dec.s1_latency_ms)
      if dec.used_system2:
        s2_calls += 1
        s2_lats.append(dec.s2_latency_ms)
        if dec.trigger_reason in s2_triggers:
          s2_triggers[dec.trigger_reason] += 1

      prev_room = room
      chosen = dec.goal
      if chosen == "PICKUP_SWORD":
        have_sword = True
        swords[room] = []
        fog.rooms[room]["swords"] = []
        edge_visits.clear()
      elif chosen == "FIGHT_GUARD":
        guard_alive[room] = False
        fog.rooms[room]["guard_alive"] = False
        edge_visits.clear()
      elif chosen == "PRESS_BUTTON":
        btn = next(
            b
            for b in fog.rooms[room]["buttons"]
            if (room, b[0], b[1]) not in pressed
        )
        pressed.add((room, btn[0], btn[1]))
        fog.record_button_pressed(room, btn[0], btn[1], opened_gate=True)
        if room in switch_rooms:
          exit_open = True
          for ex_rm in target_exits:
            fog.rooms[ex_rm]["exit_doors"] = [
                (r, c, True) for r, c, _ in fog.rooms[ex_rm].get("exit_doors", ())
            ]
        edge_visits.clear()
      elif chosen == "ENTER_EXIT_DOOR":
        cleared = True
      elif chosen.startswith("GO_"):
        move_dir = chosen[3:].lower()
        edge_visits[(room, move_dir)] = edge_visits.get((room, move_dir), 0) + 1
        nxt = int(fog.rooms[room]["room_links"][move_dir])
        kid_row = _next_sim_row(fog, room, nxt, move_dir, kid_row)
        room = nxt

      hist.append(f"rm{prev_room}:{chosen}->rm{room}")
      trajectory.append({
          "move": move_idx,
          "from_room": prev_room,
          "to_room": room,
          "goal": chosen,
          "hud_label": dec.hud_label,
          "system2": dec.used_system2,
          "trigger_reason": dec.trigger_reason,
          "s1_goal": dec.s1_goal,
          "s1_confidence": round(dec.s1_confidence, 4),
          "s2_reasoning": dec.s2_reasoning,
      })
      logging.info(
          "Sim %d [%s]: rm%d -> %s -> rm%d (s1=%s %.3f)",
          move_idx,
          "S2:" + (dec.trigger_reason or "") if dec.used_system2 else "S1",
          prev_room,
          chosen,
          room,
          dec.s1_goal,
          dec.s1_confidence,
      )
      if cleared:
        break
      if pp_t > 0:
        pp_t -= 1
        if pp_t == 0:
          tr = [room]
          pp_rm = None
      state_key = (
          room,
          have_sword,
          exit_open,
          frozenset(pressed),
          frozenset(k for k, v in guard_alive.items() if v),
      )
      loops += int(state_key in seen_states)
      seen_states.add(state_key)

  return {
      "map_path": str(map_path),
      "cleared": cleared,
      "moves": len(trajectory),
      "motor_steps": len(trajectory),
      "loops": loops,
      "s1_calls": s1_calls,
      "s2_calls": s2_calls,
      "s1_p50_ms": round(_percentile(s1_lats, 50.0), 1),
      "s1_p95_ms": round(_percentile(s1_lats, 95.0), 1),
      "s2_p50_ms": round(_percentile(s2_lats, 50.0), 1),
      "s2_p95_ms": round(_percentile(s2_lats, 95.0), 1),
      "s2_triggers": s2_triggers,
      "rooms_visited": rec_rm,
      "unique_rooms": sorted(set(rec_rm)),
      "system2_directive": system2_directive,
      "trajectory": trajectory,
  }


def simulate_hybrid_known_map(
    map_path: str | Path,
    start_room: int = 5,
    start_have_sword: bool | int = 1,
    max_moves: int = 60,
    s1_model: str = DEFAULT_S1_MODEL,
    s2_model: str = DEFAULT_S2_MODEL,
    s2_conf_threshold: float = DEFAULT_S2_CONF_THRESHOLD,
    s1_client: Any | None = None,
    strategist_factory: Callable[[], AgySdkStrategist] | None = None,
) -> dict[str, Any]:
  """Synchronous entrypoint for the offline hybrid known-map benchmark."""
  return asyncio.run(
      _simulate_hybrid_known_map_async(
          map_path=map_path,
          start_room=start_room,
          start_have_sword=start_have_sword,
          max_moves=max_moves,
          s1_model=s1_model,
          s2_model=s2_model,
          s2_conf_threshold=s2_conf_threshold,
          s1_client=s1_client,
          strategist_factory=strategist_factory,
      )
  )


def main(argv: Sequence[str]) -> None:
  """Abseil CLI entrypoint for live or offline hybrid agent runs."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected arguments: {argv[1:]}")
  f = flags.FLAGS
  if f.simulate_map:
    result = simulate_hybrid_known_map(
        map_path=f.simulate_map,
        start_room=f.start_room,
        start_have_sword=f.have_sword,
        max_moves=f.max_moves,
        s1_model=f.s1_model,
        s2_model=f.s2_model,
        s2_conf_threshold=f.s2_conf_threshold,
    )
  else:
    result = run_hybrid_episode(
        bridge=PiBridgeClient(base_url=f.bridge_url, timeout_s=35.0),
        s1_model=f.s1_model,
        s2_model=f.s2_model,
        s2_conf_threshold=f.s2_conf_threshold,
        max_turns=f.max_steps if f.max_steps > 0 else f.max_turns,
        video_out=f.video_out,
        map_out=f.map_out,
        memory_path=f.memory_path,
        use_quicksave=f.use_quicksave,
        lessons_path=f.lessons_path,
        telemetry_out=f.telemetry_out,
        trace_out=f.trace_out,
        student_weights=f.student_weights,
        student_margin=f.student_margin,
    )
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  flags.DEFINE_string(
      "bridge_url", "http://192.168.86.57:8765", "Pi bridge URL."
  )
  flags.DEFINE_string("s1_model", DEFAULT_S1_MODEL, "System 1 Decisions model.")
  flags.DEFINE_string("s2_model", DEFAULT_S2_MODEL, "System 2 SDK model.")
  flags.DEFINE_float(
      "s2_conf_threshold",
      DEFAULT_S2_CONF_THRESHOLD,
      "System 1 confidence threshold below which System 2 wakes up.",
  )
  flags.DEFINE_string("video_out", "", "Optional WebM/MP4 recording path.")
  flags.DEFINE_string("map_out", "", "Optional output map JSON path.")
  flags.DEFINE_string("memory_path", "", "Optional persistent fog map JSON path.")
  flags.DEFINE_string(
      "lessons_path", "", "Optional persistent per-level lessons JSON path."
  )
  flags.DEFINE_string(
      "telemetry_out", "", "Optional atomic live-stream telemetry JSON path."
  )
  flags.DEFINE_string(
      "trace_out", "", "Optional JSONL path to log S1/S2 teacher traces."
  )
  flags.DEFINE_string(
      "student_weights",
      "",
      "Optional compact JSON weights path for System 0 local student.",
  )
  flags.DEFINE_float(
      "student_margin",
      DEFAULT_STUDENT_MARGIN,
      "Minimum System 0 margin (top1 - top2) to skip S1/S2 escalation.",
  )
  flags.DEFINE_integer("max_turns", 180, "Max turns.", lower_bound=1)
  flags.DEFINE_integer(
      "max_steps", 0, "Max motor steps (overrides max_turns if > 0).", lower_bound=0
  )
  flags.DEFINE_boolean(
      "use_quicksave", False, "Enable F6/F9 quicksave recovery on death."
  )
  flags.DEFINE_string(
      "simulate_map", "", "Optional discovered map JSON for offline benchmark."
  )
  flags.DEFINE_integer(
      "start_room", 5, "Starting room ID for --simulate_map.", lower_bound=1
  )
  flags.DEFINE_integer(
      "have_sword", 1, "Initial sword flag (0 or 1) for --simulate_map."
  )
  flags.DEFINE_integer(
      "max_moves", 60, "Max simulated moves for --simulate_map.", lower_bound=1
  )
  app.run(main)
