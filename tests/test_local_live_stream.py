"""Unit tests for framebuffer readout, 1280x720 compositor, and online RL stream."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
from unittest import mock
import urllib.request

from absl.testing import absltest
from PIL import Image

from headless.headless_env import HeadlessSDLPoPEnv
from headless.local_live_stream import LocalFrameBroker
from headless.local_live_stream import TelemetryPolicyProxy
from headless.local_live_stream import _StreamBridgeProxy
from headless.local_live_stream import compute_speed_bonus
from headless.local_live_stream import compute_stream_temperature
from headless.local_live_stream import create_local_stream_app
from headless.local_live_stream import make_stream_reward_fn
from headless.local_live_stream import render_broadcast_frame
from headless.local_live_stream import run_online_ppo_update
from headless.ppo_policy import ActorCriticPolicy
from headless.ppo_policy import NumpyPolicyArrays
from headless.ppo_policy import forward_step_numpy
from headless.ppo_rollout import AdamWOptimizer
from headless.ppo_rollout import ppo_reward
import numpy as np
from pop_agent.simple_agent import SimpleFogMap


class LocalLiveStreamTest(absltest.TestCase):
  """Verifies framebuffer readout, 1280x720 HUD, online RL, and HTTP API."""

  def test_level1_framebuffer_is_non_blank_multicolor(self) -> None:
    env = HeadlessSDLPoPEnv(render_enabled=True)
    env.reset(1)
    env.step()
    rgb, width, height = env.get_framebuffer_rgb()
    self.assertEqual((width, height), (320, 200))
    self.assertEqual(len(rgb), 320 * 200 * 3)

    distinct_colors = {rgb[i : i + 3] for i in range(0, len(rgb), 3)}
    self.assertGreater(
        len(distinct_colors),
        5,
        f"Expected multi-color rendered frame, found {len(distinct_colors)}",
    )

  def test_clear_conditioned_speed_bonus_math(self) -> None:
    self.assertEqual(compute_speed_bonus(False, 10, 180), 0.0)
    self.assertAlmostEqual(compute_speed_bonus(True, 0, 180), 15.0)
    self.assertAlmostEqual(compute_speed_bonus(True, 90, 180), 7.5)
    self.assertEqual(compute_speed_bonus(True, 220, 180), 0.0)

  def test_stream_temperature_annealing(self) -> None:
    self.assertAlmostEqual(compute_stream_temperature(1), 0.25)
    self.assertAlmostEqual(
        compute_stream_temperature(19), 0.25 * (0.94**18), places=6
    )
    self.assertAlmostEqual(compute_stream_temperature(50), 0.05)

  def test_frozen_showcase_uses_0_2_temperature(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt = Path(tmpdir) / "ckpt.json"
      hist = Path(tmpdir) / "history.jsonl"
      observed_temps: list[float] = []
      done = threading.Event()

      def _fake_run_ep(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args
        observed_temps.append(float(kwargs["student_temperature"]))
        done.set()
        return {
            "cleared": True,
            "motor_steps": 10,
            "deaths": 0,
            "guards_defeated": 0,
            "visited_rooms": [1],
        }

      server, _, runner = create_local_stream_app(
          host="127.0.0.1",
          port=0,
          model_path="models/pop_ppo_l1234.json",
          levels=(1,),
          fps=120.0,
          max_steps=10,
          online_rl=False,
          rl_checkpoint_path=ckpt,
          history_out=hist,
      )
      try:
        with mock.patch(
            "headless.local_live_stream.simple_agent.run_episode",
            side_effect=_fake_run_ep,
        ):
          runner.start()
          self.assertTrue(done.wait(timeout=5.0))
      finally:
        runner.stop()
        server.server_close()
      self.assertGreaterEqual(len(observed_temps), 1)
      self.assertAlmostEqual(observed_temps[0], 0.2)

  def test_dead_end_revisit_penalty_and_exit_curiosity_gating(self) -> None:
    self.assertAlmostEqual(ppo_reward(dead_end_revisit=True), -1.08)
    self.assertAlmostEqual(
        ppo_reward(potion_drunk=True, injured_healed=True), 2.92
    )
    self.assertAlmostEqual(
        ppo_reward(potion_drunk=True, injured_healed=False), 2.42
    )
    self.assertAlmostEqual(ppo_reward(immediate_revisit=True), -0.13)
    self.assertAlmostEqual(
        ppo_reward(new_room=True, open_exit_known_with_sword=False), 1.42
    )
    self.assertAlmostEqual(
        ppo_reward(new_room=True, open_exit_known_with_sword=True), -0.08
    )

    fog = SimpleFogMap()
    # Room 1 connects right to Room 3; Room 3 only connects back left to Room 1.
    fog.observe({
        "drawn_room": 1,
        "have_sword": 1,
        "room_links": {"left": 0, "right": 3, "up": 0, "down": 0},
        "grid": ["__________", "__________", ".........."],
        "left_edge_col": "WWW",
        "right_edge_col": "...",
        "gates": [],
        "guard": {"alive": False},
    })
    fog.observe({
        "drawn_room": 3,
        "have_sword": 1,
        "room_links": {"left": 1, "right": 0, "up": 0, "down": 0},
        "grid": ["__________", "__________", ".........W"],
        "left_edge_col": "...",
        "right_edge_col": "WWW",
        "gates": [],
        "guard": {"alive": False},
    })
    self.assertTrue(fog.is_known_dead_end(3, have_sword=True))

    class _DummyBridge:
      latest_state: dict[str, Any] = {}
      restarted_on_turn: bool = False

    class _DummyRecorder:
      _last_fog = fog

    bridge = _DummyBridge()
    reward_fn = make_stream_reward_fn(
        bridge, _DummyRecorder(), fog, initial_room=1
    )

    # Moving into known dead-end room 3 incurs -1.0 penalty (-1.08 total).
    bridge.latest_state = {"drawn_room": 3, "have_sword": 1, "gates": []}
    self.assertAlmostEqual(reward_fn(new_room=False), -1.08)

    # Discover an open exit door in room 4 while holding sword.
    fog.observe({
        "drawn_room": 4,
        "have_sword": 1,
        "room_links": {"left": 1, "right": 0, "up": 0, "down": 0},
        "grid": ["__________", "__________", "....E....."],
        "left_edge_col": "...",
        "right_edge_col": "WWW",
        "gates": [{"row": 2, "col": 4, "type": "exit_door", "is_open": True}],
        "guard": {"alive": False},
    })
    bridge.latest_state = {"drawn_room": 4, "have_sword": 1, "gates": []}
    self.assertAlmostEqual(reward_fn(new_room=True), 1.42)

    # Subsequent new side room gets 0.0 curiosity bonus once open exit is known.
    bridge.latest_state = {"drawn_room": 5, "have_sword": 1, "gates": []}
    self.assertAlmostEqual(reward_fn(new_room=True), -0.08)

  def test_render_broadcast_frame_outputs_1280x720_rgb_with_generation(
      self,
  ) -> None:
    env = HeadlessSDLPoPEnv(render_enabled=True)
    state = env.reset(1)
    env.step()
    rgb, width, height = env.get_framebuffer_rgb()

    fog_rooms = {
        1: {
            "room_links": {"left": 0, "right": 2, "up": 0, "down": 3},
            "swords": [(1, 4)],
            "buttons": [],
            "exit_doors": [],
            "guard_alive": False,
        },
        2: {
            "room_links": {"left": 1, "right": 0, "up": 0, "down": 0},
            "swords": [],
            "buttons": [(2, 3)],
            "exit_doors": [(1, 7, True)],
            "guard_alive": True,
        },
    }
    t0 = time.perf_counter()
    img = render_broadcast_frame(
        rgb,
        width,
        height,
        state,
        fog_rooms=fog_rooms,
        ppo_goal="GO_RIGHT",
        ppo_probs={
            "GO_RIGHT": 0.78,
            "PRESS_BUTTON": 0.14,
            "GO_DOWN": 0.06,
            "GO_LEFT": 0.02,
        },
        inference_ms=0.64,
        stream_fps=12.0,
        generation=7,
        episode_num=2,
        steps=42,
        deaths=1,
        guards_defeated=1,
        rooms_discovered=2,
        level_clears=1,
        best_steps_by_level={1: 35, 2: 68},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    self.assertEqual(img.size, (1280, 720))
    self.assertEqual(img.mode, "RGB")
    self.assertLess(elapsed_ms, 50.0)
    self.assertGreater(len(img.getcolors(maxcolors=4096) or []), 10)

  def test_health_state_frame_and_broadcast_endpoints(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt = Path(tmpdir) / "live_ckpt.json"
      hist = Path(tmpdir) / "history.jsonl"
      server, _broker, runner = create_local_stream_app(
          host="127.0.0.1",
          port=0,
          model_path="models/pop_ppo_l1234.json",
          levels=(1, 2, 3, 4),
          fps=12.0,
          max_steps=60,
          online_rl=True,
          rl_batch_episodes=4,
          rl_checkpoint_path=ckpt,
          history_out=hist,
      )
      thread = threading.Thread(target=server.serve_forever, daemon=True)
      thread.start()
      runner.start()
      base_url = f"http://127.0.0.1:{server.server_port}"
      try:
        threading.Event().wait(0.25)

        with urllib.request.urlopen(f"{base_url}/health", timeout=3.0) as resp:
          self.assertEqual(resp.status, 200)
          health: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
          self.assertTrue(health["ok"])
          self.assertEqual(health["mode"], "local_headless")
          self.assertTrue(health["online_rl"])
          self.assertEqual(health["generation"], 1)
          self.assertTrue(health["connected"])

        with urllib.request.urlopen(
            f"{base_url}/frame.jpg", timeout=3.0
        ) as resp:
          self.assertEqual(resp.status, 200)
          self.assertEqual(resp.headers.get_content_type(), "image/jpeg")
          with Image.open(io.BytesIO(resp.read())) as img:
            self.assertEqual(img.format, "JPEG")
            self.assertEqual(img.size, (640, 400))

        with urllib.request.urlopen(
            f"{base_url}/broadcast.jpg", timeout=3.0
        ) as resp:
          self.assertEqual(resp.status, 200)
          self.assertEqual(resp.headers.get_content_type(), "image/jpeg")
          with Image.open(io.BytesIO(resp.read())) as img:
            self.assertEqual(img.format, "JPEG")
            self.assertEqual(img.size, (1280, 720))

        with urllib.request.urlopen(
            f"{base_url}/api/state", timeout=3.0
        ) as resp:
          self.assertEqual(resp.status, 200)
          state: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
          self.assertTrue(state["connected"])
          self.assertTrue(state["online_rl"])
          self.assertIn("generation", state)
          self.assertIn("best_steps_by_level", state)
          self.assertIn("last_rl_update", state)
          self.assertEqual(state["api_calls"], 0)
          self.assertGreaterEqual(state["level"], 1)

        for path, marker in (
            ("/", "/stream.mjpg"),
            ("/broadcast", "/broadcast.mjpg"),
        ):
          with urllib.request.urlopen(f"{base_url}{path}", timeout=3.0) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn(marker, resp.read().decode("utf-8"))
      finally:
        runner.stop()
        server.shutdown()
        server.server_close()

  def test_online_rl_batch_increments_generation_and_logs_history(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt = Path(tmpdir) / "stream_ckpt.json"
      hist = Path(tmpdir) / "stream_rl_history.jsonl"
      server, _broker, runner = create_local_stream_app(
          host="127.0.0.1",
          port=0,
          model_path="models/pop_ppo_l1234.json",
          levels=(2,),
          fps=2000.0,
          max_steps=8,
          online_rl=True,
          rl_batch_episodes=1,
          rl_checkpoint_path=ckpt,
          history_out=hist,
      )
      thread = threading.Thread(target=server.serve_forever, daemon=True)
      thread.start()
      runner.start()
      base_url = f"http://127.0.0.1:{server.server_port}"
      try:
        health: dict[str, Any] = {}
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
          with urllib.request.urlopen(
              f"{base_url}/health", timeout=3.0
          ) as resp:
            health = json.loads(resp.read().decode("utf-8"))
          if health.get("generation", 1) >= 2 and hist.is_file():
            break
          threading.Event().wait(0.1)

        self.assertGreaterEqual(health.get("generation", 0), 2)
        self.assertTrue(ckpt.is_file())
        saved_ckpt = json.loads(ckpt.read_text(encoding="utf-8"))
        self.assertGreaterEqual(saved_ckpt["generation"], 2)

        lines = [
            json.loads(line)
            for line in hist.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreaterEqual(len(lines), 1)
        expected_keys = {
            "timestamp_utc",
            "generation",
            "episode",
            "level",
            "cleared",
            "steps",
            "deaths",
            "guards",
            "rooms_visited",
            "total_reward",
            "speed_bonus",
            "failed_skills_top3",
            "death_rooms",
            "best_steps_by_level",
            "kl_div",
            "entropy",
        }
        self.assertTrue(expected_keys.issubset(lines[0].keys()))
        self.assertGreaterEqual(lines[0]["generation"], 2)
      finally:
        runner.stop()
        server.shutdown()
        server.server_close()

  def test_hud_sync_for_single_goal_and_forced_skills(self) -> None:
    broker = LocalFrameBroker(target_fps=12.0, online_rl=False)
    fog = SimpleFogMap()

    class _FakeBridge:
      def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

      def get_state(self) -> dict[str, Any]:
        return dict(self._state)

      def send_skill(self, skill: str, **kwargs: Any) -> dict[str, Any]:
        del skill, kwargs
        return {"ok": True, "status": "ok:done", "state": dict(self._state)}

    class _FakePolicy:
      def reset_memory(self) -> None:
        pass

      def decide(self, state: Any, fog: Any, goals: Any, **kwargs: Any) -> Any:
        del state, fog, goals, kwargs

        class _Dec:
          goal = "FIGHT_GUARD"
          confidence = 0.88
          latency_ms = 2.4
          probs = {"FIGHT_GUARD": 0.88, "GO_LEFT": 0.12}

        return _Dec()

    class _FakeRec:
      def maybe_archive_from_state(self, st: Any) -> None:
        del st

    pproxy = TelemetryPolicyProxy(_FakePolicy(), broker)
    # 1. Seed stale previous PPO telemetry from room 1.
    broker.update_policy_telemetry(
        goal="GO_LEFT",
        confidence=0.61,
        latency_ms=3.1,
        rooms_discovered=2,
        probs={"GO_LEFT": 0.61, "GO_UP": 0.39},
    )
    # 2. Single-exit room (len(goals) == 1) skips decide(); send_skill syncs HUD immediately.
    single_exit_state: dict[str, Any] = {
        "level": 1,
        "drawn_room": 5,
        "have_sword": 1,
        "kid": {"room": 5, "col": 4, "row": 1, "x": 115, "y": 118, "alive": True},
        "grid": ["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        "room_links": {"left": 0, "right": 6, "up": 0, "down": 0},
        "gates": [],
        "left_edge_col": "WWW",
        "right_edge_col": "W.W",
        "guard": {"alive": False},
    }
    bproxy = _StreamBridgeProxy(
        _FakeBridge(single_exit_state),  # type: ignore[arg-type]
        _FakeRec(),
        broker=broker,
        fog=fog,
        policy_proxy=pproxy,
    )
    bproxy.get_state()
    bproxy.send_skill("walk_to", col=10)
    st_hud = broker.get_state()
    self.assertEqual(st_hud["ppo_goal"], "GO_RIGHT")
    self.assertEqual(st_hud["ppo_probs"], {"GO_RIGHT": 1.0})
    self.assertEqual(st_hud["inference_ms"], 0.0)

    # 3. Forced fight_guard without prior decide() in room 7 updates HUD to FIGHT_GUARD=1.0.
    fight_state = {
        "level": 1,
        "drawn_room": 7,
        "have_sword": 1,
        "kid": {"room": 7, "col": 3, "row": 1, "x": 100, "y": 118, "alive": True},
        "grid": ["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        "room_links": {"left": 6, "right": 8, "up": 0, "down": 0},
        "gates": [],
        "left_edge_col": "W.W",
        "right_edge_col": "W.W",
        "guard": {"room": 7, "col": 6, "row": 1, "x": 142, "hp": 3, "alive": True},
    }
    bproxy._bridge = _FakeBridge(fight_state)  # type: ignore[assignment]
    bproxy.get_state()
    bproxy.send_skill("fight_guard")
    st_fight = broker.get_state()
    self.assertEqual(st_fight["ppo_goal"], "FIGHT_GUARD")
    self.assertEqual(st_fight["ppo_probs"], {"FIGHT_GUARD": 1.0})
    self.assertEqual(st_fight["inference_ms"], 0.0)

    # 4. Real multi-goal PPO decision in room 7 preserves PPO probs across fight_guard.
    pproxy.decide(fight_state, fog, {"FIGHT_GUARD": "Fight", "GO_LEFT": "Left"})
    bproxy.send_skill("fight_guard")
    st_multi = broker.get_state()
    self.assertEqual(st_multi["ppo_goal"], "FIGHT_GUARD")
    self.assertEqual(st_multi["ppo_probs"], {"FIGHT_GUARD": 0.88, "GO_LEFT": 0.12})
    self.assertAlmostEqual(st_multi["inference_ms"], 2.4, places=2)

  def test_kl_anchor_pulls_drifted_policy_toward_reference(self) -> None:
    rng = np.random.default_rng(7)
    ref_pol = ActorCriticPolicy.init_random(
        seed=7, feature_dim=6, enc1_dim=8, enc2_dim=6, mem_dim=4, pi_hid_dim=5
    )
    ref_arrays = NumpyPolicyArrays.from_policy(ref_pol)
    cur_arrays = NumpyPolicyArrays.from_policy(ref_pol)
    # Perturb cur_arrays logits head away from reference policy.
    cur_arrays.w_pi2 += 1.25
    x = rng.normal(0.0, 0.8, size=(3, 6))
    h0 = np.zeros((4,), dtype=np.float64)
    _, log_pi0, _, _ = forward_step_numpy(cur_arrays, x, h0)
    _, ref_log_pi, _, _ = forward_step_numpy(ref_arrays, x, h0)
    pi0 = np.exp(log_pi0)
    kl_before = float(np.sum(pi0 * (log_pi0 - ref_log_pi)))
    self.assertGreater(kl_before, 0.05)

    # Run KL-anchored online PPO update with zero advantage (pure KL anchor pull).
    segments = [{
        "h_init": h0,
        "steps": [{
            "x": x,
            "action_idx": 0,
            "old_logp": float(log_pi0[0]),
            "advantage": 0.0,
            "return": 0.0,
        }],
    }]
    opt = AdamWOptimizer(cur_arrays, lr=5e-3, weight_decay=0.0)
    metrics = run_online_ppo_update(
        cur_arrays,
        opt,
        segments,
        ref_arrays=ref_arrays,
        kl_beta=0.05,
        ent_coef=0.0,
        vf_coef=0.0,
        epochs=5,
    )
    _, log_pi1, _, _ = forward_step_numpy(cur_arrays, x, h0)
    pi1 = np.exp(log_pi1)
    kl_after = float(np.sum(pi1 * (log_pi1 - ref_log_pi)))
    self.assertGreater(metrics["ref_kl"], 0.0)
    self.assertLess(kl_after, kl_before)

  def test_zero_viewers_skips_rendering_and_resumes_on_viewer_or_snapshot(
      self,
  ) -> None:
    from headless import local_live_stream as lls

    orig_render = lls.render_broadcast_frame
    orig_encode = lls.encode_rgb_to_jpeg
    render_calls = 0
    encode_calls = 0

    def _counting_render(*args: Any, **kwargs: Any) -> Image.Image:
      nonlocal render_calls
      render_calls += 1
      return orig_render(*args, **kwargs)

    def _counting_encode(*args: Any, **kwargs: Any) -> bytes:
      nonlocal encode_calls
      encode_calls += 1
      return orig_encode(*args, **kwargs)

    with (
        mock.patch.object(lls, "render_broadcast_frame", side_effect=_counting_render),
        mock.patch.object(lls, "encode_rgb_to_jpeg", side_effect=_counting_encode),
        tempfile.TemporaryDirectory() as tmpdir,
    ):
      ckpt = Path(tmpdir) / "ckpt.json"
      hist = Path(tmpdir) / "history.jsonl"
      server, broker, runner = create_local_stream_app(
          host="127.0.0.1",
          port=0,
          model_path="models/pop_ppo_l1234.json",
          levels=(1,),
          fps=30.0,
          max_steps=40,
          online_rl=False,
          rl_checkpoint_path=ckpt,
          history_out=hist,
      )
      # Initial frame #1 was rendered at construction.
      self.assertEqual(render_calls, 1)
      self.assertEqual(encode_calls, 1)
      self.assertEqual(broker.active_viewers, 0)

      thread = threading.Thread(target=server.serve_forever, daemon=True)
      thread.start()
      runner.start()
      base_url = f"http://127.0.0.1:{server.server_port}"
      try:
        # 1. With active_viewers == 0, ticks run without PIL compositing or JPEG encode.
        render_calls = 0
        encode_calls = 0
        threading.Event().wait(0.35)
        self.assertEqual(render_calls, 0)
        self.assertEqual(encode_calls, 0)

        # 2. On-demand /broadcast.jpg snapshot renders exactly once and stays idle after.
        with urllib.request.urlopen(
            f"{base_url}/broadcast.jpg", timeout=3.0
        ) as resp:
          self.assertEqual(resp.status, 200)
          with Image.open(io.BytesIO(resp.read())) as img:
            self.assertEqual(img.size, (1280, 720))
        self.assertEqual(render_calls, 1)
        self.assertEqual(encode_calls, 1)

        threading.Event().wait(0.25)
        self.assertEqual(render_calls, 1)
        self.assertEqual(encode_calls, 1)

        # 3. Connecting a viewer (/broadcast.mjpg) immediately resumes rendering.
        with urllib.request.urlopen(
            f"{base_url}/broadcast.mjpg", timeout=3.0
        ) as mjpg_resp:
          deadline = time.monotonic() + 3.0
          while time.monotonic() < deadline and render_calls < 3:
            line = mjpg_resp.readline()
            if not line:
              break
        self.assertGreaterEqual(render_calls, 3)
        self.assertGreaterEqual(encode_calls, 3)

        # Wait briefly for handler cleanup and verify viewer count returns to 0.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and broker.active_viewers > 0:
          threading.Event().wait(0.02)
        self.assertEqual(broker.active_viewers, 0)
      finally:
        runner.stop()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
  absltest.main()
