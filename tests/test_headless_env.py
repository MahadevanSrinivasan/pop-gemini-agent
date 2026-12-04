"""Unit tests and throughput benchmark for HeadlessSDLPoPEnv."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from typing import Any

from absl import logging
from absl.testing import absltest

from headless.headless_env import HeadlessSDLPoPEnv

_EXPECTED_TOP_KEYS = frozenset({
    "ok",
    "pid",
    "level",
    "drawn_room",
    "have_sword",
    "hitp_curr",
    "hitp_max",
    "guardhp_curr",
    "kid",
    "guard",
    "room_links",
    "above_bottom_row",
    "below_top_row",
    "left_edge_col",
    "right_edge_col",
    "grid",
    "grid_overlay",
    "gates",
})


class HeadlessSDLPoPEnvTest(absltest.TestCase):
  """Verifies authentic 1989 SDLPoP physics, snapshots, and throughput."""

  _env: HeadlessSDLPoPEnv

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    cls._env = HeadlessSDLPoPEnv()

  def _assert_valid_state_schema(self, state: dict[str, Any]) -> None:
    """Asserts that `state` matches pi_bridge.py's GET /state schema."""
    self.assertTrue(_EXPECTED_TOP_KEYS.issubset(state.keys()))
    self.assertTrue(state["ok"])
    self.assertEqual(len(state["grid"]), 3)
    for row in state["grid"]:
      self.assertEqual(len(row), 10)
    self.assertEqual(len(state["grid_overlay"]), 3)
    for row in state["grid_overlay"]:
      self.assertEqual(len(row), 10)
    self.assertSetEqual(
        set(state["room_links"].keys()), {"left", "right", "up", "down"}
    )
    self.assertIn("x", state["kid"])
    self.assertIn("y", state["kid"])
    self.assertIn("curr_seq", state["kid"])
    self.assertIn("hp", state["guard"])

  def test_reset_level_1_authentic_defaults(self) -> None:
    state = self._env.reset(1)
    self._assert_valid_state_schema(state)
    self.assertEqual(state["level"], 1)
    self.assertEqual(state["drawn_room"], 1)
    self.assertEqual(state["hitp_curr"], 3)
    self.assertEqual(state["hitp_max"], 3)
    self.assertEqual(state["have_sword"], 0)
    self.assertTrue(state["kid"]["alive"])
    self.assertEqual(state["kid"]["room"], 1)

  def test_reset_level_2_authentic_defaults(self) -> None:
    state = self._env.reset(2)
    self._assert_valid_state_schema(state)
    self.assertEqual(state["level"], 2)
    self.assertEqual(state["drawn_room"], 5)
    self.assertEqual(state["hitp_curr"], 3)
    self.assertEqual(state["hitp_max"], 3)
    self.assertEqual(state["have_sword"], 1)
    self.assertTrue(state["kid"]["alive"])
    self.assertEqual(state["kid"]["room"], 5)

  def test_movement_right_and_left(self) -> None:
    # Level 1 starts with Kid falling into room 1 (~12 ticks to land).
    self._env.reset(1)
    state = self._env.get_state()
    for _ in range(15):
      state = self._env.step()
    self.assertTrue(state["kid"]["alive"])

    start_x = state["kid"]["x"]
    start_room = state["kid"]["room"]
    for _ in range(20):
      state = self._env.step(right=True)
    self.assertEqual(state["kid"]["dir"], "R")
    # Kid either moved right within the room or crossed right into next room.
    moved_right = (state["kid"]["room"] != start_room) or (
        state["kid"]["x"] > start_x
    )
    self.assertTrue(
        moved_right,
        f"Expected Kid to move right from x={start_x}, got {state['kid']}",
    )

    # Settle briefly, then run left for 20 ticks and verify x decreases.
    for _ in range(10):
      state = self._env.step()
    before_left_x = state["kid"]["x"]
    before_left_room = state["kid"]["room"]
    for _ in range(20):
      state = self._env.step(left=True)
    self.assertEqual(state["kid"]["dir"], "L")
    moved_left = (state["kid"]["room"] != before_left_room) or (
        state["kid"]["x"] < before_left_x
    )
    self.assertTrue(
        moved_left,
        f"Expected Kid to move left from x={before_left_x}, got {state['kid']}",
    )

  def test_snapshot_save_and_load_determinism(self) -> None:
    self._env.reset(1)
    for _ in range(16):
      self._env.step()
    snap = self._env.save_snapshot()
    saved_state = self._env.get_state()

    # Advance 25 ticks moving right so position diverges.
    for _ in range(25):
      moved_state = self._env.step(right=True)
    self.assertNotEqual(
        (moved_state["kid"]["room"], moved_state["kid"]["x"]),
        (saved_state["kid"]["room"], saved_state["kid"]["x"]),
    )

    # Restore snapshot and verify exact state match + deterministic rollout.
    self._env.load_snapshot(snap)
    restored_state = self._env.get_state()
    self.assertEqual(restored_state["kid"]["room"], saved_state["kid"]["room"])
    self.assertEqual(restored_state["kid"]["x"], saved_state["kid"]["x"])
    self.assertEqual(restored_state["kid"]["y"], saved_state["kid"]["y"])
    self.assertEqual(restored_state["hitp_curr"], saved_state["hitp_curr"])

    # Roll forward 15 ticks twice from the same snapshot and compare.
    traj_a: list[tuple[int, int, int, int]] = []
    for _ in range(15):
      st = self._env.step(right=True)
      traj_a.append(
          (st["kid"]["room"], st["kid"]["x"], st["kid"]["y"], st["kid"]["frame"])
      )

    self._env.load_snapshot(snap)
    traj_b: list[tuple[int, int, int, int]] = []
    for _ in range(15):
      st = self._env.step(right=True)
      traj_b.append(
          (st["kid"]["room"], st["kid"]["x"], st["kid"]["y"], st["kid"]["frame"])
      )
    self.assertEqual(traj_a, traj_b)

  def test_room_transition_and_cross_level_snapshot(self) -> None:
    self._env.reset(1)
    for _ in range(15):
      self._env.step()
    for _ in range(70):
      self._env.step(right=True)
    st = self._env.get_state()
    for _ in range(30):
      st = self._env.step(left=True)
      if st["drawn_room"] == 2:
        break
    self.assertEqual(st["drawn_room"], 2)
    self.assertEqual(st["kid"]["room"], 2)

    snap = self._env.save_snapshot()
    self._env.reset(2)
    self.assertEqual(self._env.get_state()["level"], 2)
    self._env.load_snapshot(snap)
    restored = self._env.get_state()
    self.assertEqual(restored["level"], 1)
    self.assertEqual(restored["drawn_room"], 2)

  def test_throughput_benchmark_10000_ticks(self) -> None:
    num_ticks = 10_000
    self._env.reset(1)
    snap = self._env.save_snapshot()

    # 1. Full Python step() including state dict construction.
    t0 = time.perf_counter()
    for i in range(num_ticks):
      if i % 500 == 0:
        self._env.load_snapshot(snap)
      self._env.step(right=(i % 40 < 20), left=(i % 40 >= 20))
    elapsed_step = time.perf_counter() - t0
    ticks_per_sec_step = num_ticks / elapsed_step
    speedup_step = ticks_per_sec_step / 12.0

    # 2. Fast C physics step_raw_fast() + periodic get_state().
    self._env.load_snapshot(snap)
    t1 = time.perf_counter()
    for i in range(num_ticks):
      if i % 500 == 0:
        self._env.load_snapshot(snap)
      self._env.step_raw_fast(right=(i % 40 < 20), left=(i % 40 >= 20))
    elapsed_raw = time.perf_counter() - t1
    ticks_per_sec_raw = num_ticks / elapsed_raw
    speedup_raw = ticks_per_sec_raw / 12.0

    logging.info(
        "Benchmark (%d ticks): step()=%.1f ticks/s (%.1fx 12Hz), "
        "raw=%.1f ticks/s (%.1fx 12Hz)",
        num_ticks,
        ticks_per_sec_step,
        speedup_step,
        ticks_per_sec_raw,
        speedup_raw,
    )
    print(
        f"\n[BENCHMARK] step(): {ticks_per_sec_step:,.0f} ticks/sec "
        f"({speedup_step:,.1f}x real-time @ 12Hz) | "
        f"raw C step: {ticks_per_sec_raw:,.0f} ticks/sec "
        f"({speedup_raw:,.1f}x real-time @ 12Hz)"
    )

    self.assertGreater(speedup_step, 500.0)

  def test_render_disabled_vs_enabled_sprite_hitbox_parity(self) -> None:
    probe_code = (
        "import json; from headless.headless_env import HeadlessSDLPoPEnv; "
        "env = HeadlessSDLPoPEnv(render_enabled=%s); env.reset(4); "
        "out = [(env.step(right=(i%%30<18), up=(i in (22, 48)))['kid']['x'], "
        "env.get_state()['kid']['col']) for i in range(60)]; "
        "print(json.dumps(out))"
    )
    res_false = subprocess.check_output(
        [sys.executable, "-c", probe_code % "False"], text=True
    )
    res_true = subprocess.check_output(
        [sys.executable, "-c", probe_code % "True"], text=True
    )
    self.assertEqual(json.loads(res_false), json.loads(res_true))

  def test_feather_fall_persists_and_decodes_tile(self) -> None:
    self._env.reset(7)
    st0 = self._env.get_state()
    self.assertEqual(st0["is_feather_fall"], 0)
    self._env._lib.feather_fall()
    self.assertGreater(self._env.get_state()["is_feather_fall"], 0)
    for _ in range(15):
      self._env.step()
    self.assertGreater(self._env.get_state()["is_feather_fall"], 0)
    for _ in range(220):
      self._env.step()
    self.assertEqual(self._env.get_state()["is_feather_fall"], 0)


if __name__ == "__main__":
  absltest.main()
