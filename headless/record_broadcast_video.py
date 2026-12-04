"""Records a 1280x720 @ 12 FPS Zero-LLM PPO broadcast WebM demo from SDLPoP.

Runs ``ActorCriticPolicy`` in-process via ``HeadlessSDLPoPEnv(render_enabled=True)``
and ``HeadlessPiBridge`` (0 LLM API calls, blank-slate fog-of-war,
``use_quicksave=False``, authentic ``start_hitp=3``), composites each 12 Hz
tick using ``render_broadcast_frame`` from ``headless.local_live_stream``, and
streams MJPEG frames directly into Playwright's ``ffmpeg`` binary
(``pop_agent.recorder.DEFAULT_FFMPEG_BIN``) to encode a crisp VP9 ``.webm``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import io
import json
from pathlib import Path
import random
import subprocess
from typing import Any

from absl import app
from absl import flags
from absl import logging
from PIL import Image

from headless.headless_bridge import HeadlessPiBridge
from headless.headless_env import HeadlessSDLPoPEnv
from headless.local_live_stream import render_broadcast_frame  # Defines model_path, fps, max_steps flags.
from headless.ppo_policy import ActorCriticPolicy
from headless.ppo_policy import load_policy
from pop_agent import recorder as pop_recorder
from pop_agent import simple_agent

FLAGS = flags.FLAGS

flags.DEFINE_integer("level", 3, "SDLPoP level to record (1..14).", lower_bound=1)
flags.DEFINE_string(
    "out_video",
    "",
    "Output .webm file path.",
)
flags.DEFINE_string(
    "out_sample_png",
    "",
    "Optional output path for a mid-run 1280x720 sample PNG frame.",
)
flags.DEFINE_integer(
    "seed", 0, "Starting RNG seed for finding a clean clear.", lower_bound=0
)
flags.DEFINE_integer(
    "max_attempts",
    10,
    "Maximum candidate seeds to try when searching for a clean clear.",
    lower_bound=1,
)
flags.DEFINE_boolean(
    "prefer_zero_deaths",
    True,
    "Prefer a 0-death clear if found within --max_attempts.",
)
flags.DEFINE_float(
    "temperature",
    0.0,
    "Base sampling temperature for the PPO policy (0.0 = greedy).",
    lower_bound=0.0,
)
flags.DEFINE_integer("generation", 1, "Generation badge shown in HUD.", lower_bound=1)

_SKILL_TO_GOAL: dict[str, str] = {
    "fight_guard": "FIGHT_GUARD",
    "drink_potion": "DRINK_POTION",
    "pickup": "PICKUP_SWORD",
    "enter_exit_door": "ENTER_EXIT_DOOR",
}


@dataclass
class _PolicyTelemetry:
  """Mutable snapshot of the most recent PPO/forced decision for HUD rendering."""

  goal: str = "INIT"
  confidence: float = 0.0
  probs: dict[str, float] | None = None
  latency_ms: float = 0.0


class _PolicyTelemetryProxy:
  """Read-only wrapper around ``ActorCriticPolicy`` capturing HUD telemetry."""

  def __init__(self, policy: ActorCriticPolicy) -> None:
    self._policy = policy
    self.telemetry = _PolicyTelemetry(probs={})

  def reset_memory(self) -> None:
    """Resets the recurrent GRU hidden state."""
    self._policy.reset_memory()
    self.telemetry = _PolicyTelemetry(probs={})

  def set_forced_goal(
      self,
      goal: str,
      *,
      confidence: float = 1.0,
      probs: Mapping[str, float] | None = None,
      latency_ms: float = 0.0,
  ) -> None:
    """Updates HUD telemetry for single-goal or deterministic skill overrides."""
    clean_probs = dict(probs) if probs else {str(goal): float(confidence)}
    self.telemetry = _PolicyTelemetry(
        goal=str(goal),
        confidence=float(confidence),
        probs=clean_probs,
        latency_ms=float(latency_ms),
    )

  def decide(
      self,
      state: Mapping[str, Any],
      fog: Any,
      goals: Mapping[str, str],
      **kwargs: Any,
  ) -> Any:
    """Forwards ``decide`` and stores goal, candidate probs, and latency."""
    decision = self._policy.decide(state, fog, goals, **kwargs)
    self.telemetry = _PolicyTelemetry(
        goal=str(decision.goal),
        confidence=float(decision.confidence),
        probs=dict(getattr(decision, "probs", None) or {}),
        latency_ms=float(decision.latency_ms),
    )
    return decision


class _HudBridgeProxy:
  """Forwards bridge calls while keeping HUD goal synced on skill overrides."""

  def __init__(
      self, bridge: HeadlessPiBridge, telemetry_proxy: _PolicyTelemetryProxy
  ) -> None:
    self._bridge = bridge
    self._telemetry_proxy = telemetry_proxy

  def __getattr__(self, name: str) -> Any:
    return getattr(self._bridge, name)

  def send_skill(self, skill: str, **kwargs: Any) -> dict[str, Any]:
    """Syncs deterministic/forced skill goals before executing ``send_skill``."""
    mapped = _SKILL_TO_GOAL.get(skill)
    if mapped and self._telemetry_proxy.telemetry.goal != mapped:
      self._telemetry_proxy.set_forced_goal(mapped)
    elif skill == "blind_sprint" and kwargs.get("dir") in ("L", "R"):
      sprint_goal = "GO_LEFT" if kwargs["dir"] == "L" else "GO_RIGHT"
      if self._telemetry_proxy.telemetry.goal != sprint_goal:
        self._telemetry_proxy.set_forced_goal(sprint_goal)
    return self._bridge.send_skill(skill, **kwargs)


@contextmanager
def _patched_simple_agent_decide(
    telemetry_proxy: _PolicyTelemetryProxy,
) -> Iterator[None]:
  """Temporarily hooks ``simple_agent._decide`` so 1-goal turns update HUD."""
  orig_decide = simple_agent._decide  # pylint: disable=protected-access

  def _wrapped_decide(*args: Any, **kwargs: Any) -> tuple[str, float, float, int]:
    goal, conf, lat, calls = orig_decide(*args, **kwargs)
    probs_out = kwargs.get("probs_out")
    probs = (
        dict(probs_out)
        if isinstance(probs_out, Mapping) and probs_out
        else {goal: 1.0}
    )
    telemetry_proxy.set_forced_goal(
        goal, confidence=conf, probs=probs, latency_ms=lat
    )
    return goal, conf, lat, calls

  simple_agent._decide = _wrapped_decide  # pylint: disable=protected-access
  try:
    yield
  finally:
    simple_agent._decide = orig_decide  # pylint: disable=protected-access


class _StreamingBroadcastEncoder:
  """Streams 1280x720 broadcast frames over stdin into VP9 ``ffmpeg``."""

  def __init__(
      self,
      env: HeadlessSDLPoPEnv,
      policy_proxy: _PolicyTelemetryProxy,
      out_webm: Path,
      target_level: int,
      *,
      fps: int = 12,
      generation: int = 1,
      capture_samples: bool = False,
  ) -> None:
    self._env = env
    self._policy_proxy = policy_proxy
    self._out_webm = out_webm
    self._target_level = int(target_level)
    self._fps = int(fps)
    self._generation = int(generation)
    self._capture_samples = bool(capture_samples)

    self._live_fog = simple_agent.SimpleFogMap()
    self._steps = 0
    self._deaths = 0
    self._guards_defeated = 0
    self._level_clears = 0
    self._in_post_clear = False
    self._prev_render_level = int(target_level)
    self._prev_kid_alive = True
    self._prev_guard_room = 0
    self._prev_guard_alive = False
    self._frame_count = 0
    self._multi_samples: list[bytes] = []
    self._fight_samples: list[bytes] = []
    self._fallback_png: bytes | None = None
    self._proc: subprocess.Popen[bytes] | None = None
    self._jpeg_buf = io.BytesIO()

  def mark_cleared(self) -> None:
    """Switches HUD into post-clear celebration mode for next-level frames."""
    self._level_clears = 1
    self._in_post_clear = True
    self._policy_proxy.set_forced_goal(
        "NEXT_LEVEL",
        confidence=1.0,
        probs={"NEXT_LEVEL": 1.0},
    )

  @property
  def frame_count(self) -> int:
    """Returns number of frames streamed so far."""
    return self._frame_count

  def start(self) -> None:
    """Spawns the VP9 ``ffmpeg`` encoder subprocess."""
    ffmpeg_bin = Path(pop_recorder.DEFAULT_FFMPEG_BIN)
    if not ffmpeg_bin.is_file():
      raise FileNotFoundError(f"ffmpeg binary not found: {ffmpeg_bin}")
    self._out_webm.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg_bin),
        "-y",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-framerate",
        str(self._fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "30",
        "-b:v",
        "0",
        "-deadline",
        "realtime",
        "-cpu-used",
        "8",
        "-row-mt",
        "1",
        "-threads",
        "8",
        str(self._out_webm),
    ]
    self._proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

  def finish(self) -> None:
    """Closes stdin, waits for ``ffmpeg`` to exit, and checks return code."""
    if self._proc is None:
      return
    proc = self._proc
    self._proc = None
    if proc.stdin is not None:
      try:
        proc.stdin.close()
      except BrokenPipeError:
        pass
    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    rc = proc.wait()
    if rc != 0:
      raise RuntimeError(
          f"ffmpeg failed ({rc}): {stderr_bytes.decode('utf-8', errors='replace')}"
      )

  def pick_sample_png(self) -> bytes | None:
    """Returns a mid-run lossless PNG frame with populated minimap and HUD."""
    if self._fight_samples:
      return self._fight_samples[len(self._fight_samples) // 2]
    if self._multi_samples:
      return self._multi_samples[len(self._multi_samples) // 2]
    return self._fallback_png

  def on_tick(self) -> None:
    """Renders one 1280x720 broadcast frame and writes it to ``ffmpeg``."""
    if self._proc is None or self._proc.stdin is None:
      return
    state = self._env.get_state()
    lvl = int(state.get("level", self._target_level) or self._target_level)
    if not self._in_post_clear and lvl != self._target_level:
      return
    if lvl != self._prev_render_level:
      self._live_fog = simple_agent.SimpleFogMap()
      self._prev_kid_alive = True
      self._prev_guard_alive = False
      self._prev_guard_room = 0
      self._prev_render_level = lvl

    kid = state.get("kid", {})
    kid_alive = bool(isinstance(kid, Mapping) and kid.get("alive", True))
    died_now = self._prev_kid_alive and not kid_alive
    if died_now and not self._in_post_clear:
      self._deaths += 1
    self._prev_kid_alive = kid_alive

    guard = state.get("guard", {})
    g_alive = bool(isinstance(guard, Mapping) and guard.get("alive", False))
    g_rm = int(guard.get("room", 0) or 0) if isinstance(guard, Mapping) else 0
    if (
        not self._in_post_clear
        and self._prev_guard_alive
        and not g_alive
        and g_rm == self._prev_guard_room
        and kid_alive
    ):
      self._guards_defeated += 1
    self._prev_guard_alive = g_alive
    self._prev_guard_room = g_rm

    if not self._in_post_clear:
      self._steps += 1
    self._live_fog.observe(state, died=died_now)

    rgb, w, h = self._env.get_framebuffer_rgb()
    tel = self._policy_proxy.telemetry
    probs = tel.probs or {}
    img: Image.Image = render_broadcast_frame(
        rgb,
        w,
        h,
        state,
        fog_rooms=self._live_fog.rooms,
        ppo_goal=tel.goal,
        ppo_probs=probs,
        inference_ms=tel.latency_ms,
        stream_fps=float(self._fps),
        generation=self._generation,
        episode_num=1,
        steps=self._steps,
        deaths=self._deaths,
        guards_defeated=self._guards_defeated,
        rooms_discovered=len(self._live_fog.rooms),
        level_clears=self._level_clears,
        best_steps_by_level={},
    )

    self._jpeg_buf.seek(0)
    self._jpeg_buf.truncate(0)
    img.save(self._jpeg_buf, format="JPEG", quality=88)
    self._proc.stdin.write(self._jpeg_buf.getvalue())

    if self._capture_samples and not self._in_post_clear:
      is_active_fight = (
          tel.goal == "FIGHT_GUARD"
          and g_alive
          and len(self._live_fog.rooms) >= 4
          and self._frame_count % 12 == 0
      )
      is_multi_choice = (
          len(self._live_fog.rooms) >= 4
          and len(probs) >= 2
          and self._frame_count % 24 == 0
      )
      if is_active_fight or is_multi_choice or self._frame_count == 0:
        png_buf = io.BytesIO()
        img.save(png_buf, format="PNG", compress_level=1)
        png_bytes = png_buf.getvalue()
        if is_active_fight:
          self._fight_samples.append(png_bytes)
        elif is_multi_choice:
          self._multi_samples.append(png_bytes)
        else:
          self._fallback_png = png_bytes

    self._frame_count += 1


def _find_clean_seed(
    env: HeadlessSDLPoPEnv,
    policy: ActorCriticPolicy,
    level: int,
    *,
    max_steps: int,
    start_seed: int,
    max_attempts: int,
    prefer_zero_deaths: bool,
    temperature: float,
) -> tuple[int, bytes]:
  """Finds a seed and initial C snapshot that clears ``level`` cleanly."""
  env.set_render_enabled(False)
  bridge = HeadlessPiBridge(env=env, start_level=level, auto_advance_level=True)
  best_clear_seed: int | None = None
  best_clear_snap: bytes | None = None
  best_clear_key: tuple[int, int] | None = None
  try:
    with bridge.accelerated_sleep():
      for offset in range(max_attempts):
        cand_seed = start_seed + offset
        bridge.reset(level)
        pre_run_snap = bridge.save_snapshot()
        policy.reset_memory()
        summary = simple_agent.run_episode(
            bridge,
            client=None,
            max_steps=max_steps,
            memory_path="",
            use_quicksave=False,
            student_policy=policy,
            student_margin=0.0,
            student_temperature=temperature,
            student_rng=random.Random(cand_seed),
        )
        cleared = bool(summary.get("cleared"))
        deaths = int(summary.get("deaths", 0) or 0)
        steps = int(summary.get("motor_steps", 0) or 0)
        logging.info(
            "Seed probe L%d seed=%d: cleared=%s steps=%d deaths=%d",
            level,
            cand_seed,
            cleared,
            steps,
            deaths,
        )
        if cleared:
          if not prefer_zero_deaths or deaths == 0:
            return cand_seed, pre_run_snap
          key = (deaths, steps)
          if best_clear_key is None or key < best_clear_key:
            best_clear_key = key
            best_clear_seed = cand_seed
            best_clear_snap = pre_run_snap
  finally:
    bridge.close()

  if best_clear_seed is not None and best_clear_snap is not None:
    return best_clear_seed, best_clear_snap
  raise RuntimeError(
      f"No level {level} clear found in {max_attempts} attempts starting at seed {start_seed}."
  )


def record_level_broadcast(
    *,
    level: int,
    model_path: str | Path,
    out_video: str | Path,
    out_sample_png: str | Path = "",
    fps: int = 12,
    max_steps: int = 260,
    seed: int = 0,
    max_attempts: int = 10,
    prefer_zero_deaths: bool = True,
    temperature: float = 0.0,
    generation: int = 1,
) -> dict[str, Any]:
  """Records a 1280x720 broadcast WebM video for a single level clear.

  Args:
    level: SDLPoP level number (``1..14``).
    model_path: Path to trained ``ActorCriticPolicy`` JSON weights.
    out_video: Destination ``.webm`` path.
    out_sample_png: Optional destination path for a mid-run 1280x720 PNG frame.
    fps: Target frame rate (default ``12``).
    max_steps: Maximum motor steps for the episode.
    seed: Starting RNG seed.
    max_attempts: Number of candidate seeds to probe if needed.
    prefer_zero_deaths: Whether to prefer a 0-death clear.
    temperature: Policy sampling temperature.
    generation: Generation counter displayed in the broadcast HUD.

  Returns:
    Dictionary with recording metrics (``level``, ``seed``, ``cleared``,
    ``steps``, ``deaths``, ``frames``, ``duration_s``, ``size_mb``, etc.).

  Raises:
    RuntimeError: If the episode fails to clear ``level`` during recording.
  """
  policy = load_policy(model_path)
  env = HeadlessSDLPoPEnv(render_enabled=True)
  chosen_seed, pre_run_snap = _find_clean_seed(
      env,
      policy,
      level,
      max_steps=max_steps,
      start_seed=seed,
      max_attempts=max_attempts,
      prefer_zero_deaths=prefer_zero_deaths,
      temperature=temperature,
  )

  out_webm = Path(out_video)
  env.set_render_enabled(True)
  bridge = HeadlessPiBridge(env=env, start_level=level, auto_advance_level=True)
  proxy = _PolicyTelemetryProxy(policy)
  hud_bridge = _HudBridgeProxy(bridge, proxy)
  encoder = _StreamingBroadcastEncoder(
      env,
      proxy,
      out_webm,
      level,
      fps=fps,
      generation=generation,
      capture_samples=bool(out_sample_png),
  )

  try:
    encoder.start()
    proxy.reset_memory()
    bridge.reset(level)
    bridge.load_snapshot(pre_run_snap)
    env.set_tick_callback(encoder.on_tick)
    with bridge.accelerated_sleep(), _patched_simple_agent_decide(proxy):
      summary = simple_agent.run_episode(
          hud_bridge,
          client=None,
          max_steps=max_steps,
          memory_path="",
          use_quicksave=False,
          student_policy=proxy,
          student_margin=0.0,
          student_temperature=temperature,
          student_rng=random.Random(chosen_seed),
      )
      if summary.get("cleared"):
        st_post = bridge.get_state()
        if int(st_post.get("level", level) or level) <= level and level < 14:
          bridge.reset(level + 1)
        encoder.mark_cleared()
        tail_frames = max(1, int(round(2.0 * fps)))
        hang_ticks = 0
        for _ in range(tail_frames):
          k_post = bridge.get_state().get("kid", {})
          act_post = int(k_post.get("action", 0) or 0)
          if act_post in (3, 4, 7):
            bridge.send_events([{"key": "LEFTSHIFT", "down": True}])
          elif act_post in (2, 6):
            hang_ticks += 1
            if hang_ticks >= 4:
              bridge.send_events([{"key": "UP", "down": True}])
          else:
            bridge.send_events(
                [{"key": "LEFTSHIFT", "down": False}, {"key": "UP", "down": False}]
            )
          bridge.step_ticks(1)
        bridge.send_events(
            [{"key": "LEFTSHIFT", "down": False}, {"key": "UP", "down": False}]
        )
  finally:
    env.set_tick_callback(None)
    bridge.close()
    encoder.finish()

  cleared = bool(summary.get("cleared"))
  if not cleared:
    raise RuntimeError(
        f"Level {level} failed to clear during rendered recording (seed={chosen_seed})."
    )

  frame_count = encoder.frame_count
  if frame_count <= 0:
    raise RuntimeError("No broadcast frames were captured.")

  if out_sample_png:
    sample_bytes = encoder.pick_sample_png()
    if sample_bytes is not None:
      sample_dest = Path(out_sample_png)
      sample_dest.parent.mkdir(parents=True, exist_ok=True)
      sample_dest.write_bytes(sample_bytes)

  size_bytes = out_webm.stat().st_size
  return {
      "level": level,
      "seed": chosen_seed,
      "cleared": cleared,
      "steps": int(summary.get("motor_steps", 0) or 0),
      "deaths": int(summary.get("deaths", 0) or 0),
      "guards_defeated": int(summary.get("guards_defeated", 0) or 0),
      "rooms_visited": len(summary.get("visited_rooms", ())),
      "api_calls": int(summary.get("api_calls", 0) or 0),
      "frames": frame_count,
      "fps": fps,
      "duration_s": round(frame_count / float(fps), 2),
      "size_bytes": size_bytes,
      "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
      "out_video": str(out_webm),
      "out_sample_png": str(out_sample_png) if out_sample_png else "",
  }


def main(argv: Sequence[str]) -> None:
  """Abseil CLI entrypoint for recording a 1280x720 PPO broadcast WebM."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected arguments: {argv[1:]}")
  f = FLAGS
  if not f.out_video:
    raise app.UsageError("--out_video is required.")
  metrics = record_level_broadcast(
      level=f.level,
      model_path=f.model_path,
      out_video=f.out_video,
      out_sample_png=f.out_sample_png,
      fps=max(1, int(round(f.fps))),
      max_steps=f.max_steps,
      seed=f.seed,
      max_attempts=f.max_attempts,
      prefer_zero_deaths=f.prefer_zero_deaths,
      temperature=f.temperature,
      generation=f.generation,
  )
  print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
  app.run(main)
