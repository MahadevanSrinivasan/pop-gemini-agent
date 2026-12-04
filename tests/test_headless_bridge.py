"""Unit tests and Level 1 live smoke test for HeadlessPiBridge."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any
from unittest import mock

from absl import logging
from absl.testing import absltest

from headless import headless_bridge
from headless import headless_env
from headless.headless_bridge import HeadlessPiBridge
from pop_agent import simple_agent


class _DummyStudentPolicy:
  """Deterministic zero-LLM policy that selects the first legal goal."""

  def decide(
      self,
      state: dict[str, Any],
      fog: Any,
      goals: dict[str, str],
      **kwargs: Any,
  ) -> Any:
    del state, fog, kwargs
    choice = next(iter(goals))

    class _Decision:
      def __init__(self, goal: str) -> None:
        self.goal = goal
        self.confidence = 1.0
        self.margin = 1.0
        self.latency_ms = 0.01

    return _Decision(choice)


class HeadlessPiBridgeTest(absltest.TestCase):
  """Verifies PiBridgeClient compatibility, skills, and Level 1 clearing."""

  _bridge: HeadlessPiBridge

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    cls._bridge = HeadlessPiBridge(start_level=1)

  def test_client_interface_and_events_macros(self) -> None:
    self.assertTrue(self._bridge.health()["ok"])
    st0 = self._bridge.reset(1)
    self.assertEqual(st0["level"], 1)
    self.assertEqual(st0["drawn_room"], 1)

    # Wait for Kid's initial fall & stand-up in room 1 via send_events sleep.
    ev_res = self._bridge.send_events([{"sleep": 1.8}])
    self.assertTrue(ev_res["ok"])
    st1 = self._bridge.get_state()
    self.assertTrue(st1["kid"]["alive"])

    # step_right macro advances Kid without real-time sleep.
    x_before = st1["kid"]["x"]
    mac_res = self._bridge.send_macro("step_right")
    self.assertTrue(mac_res["ok"])
    self._bridge.send_events([{"sleep": 0.4}])
    st2 = self._bridge.get_state()
    self.assertGreater(st2["kid"]["x"], x_before)

    # execute_skill and send_skill share identical behavior.
    sk_res = self._bridge.execute_skill("walk_to", {"col": 2})
    self.assertTrue(sk_res["ok"])
    self.assertIn(sk_res["status"], ("ok", "reached"))
    self.assertIn("room_changed", sk_res)

    # restart_level macro resets cleanly to room 1.
    self._bridge.send_macro("restart_level")
    st_rst = self._bridge.get_state()
    self.assertEqual(st_rst["level"], 1)
    self.assertEqual(st_rst["drawn_room"], 1)

  def test_snapshots_on_bridge(self) -> None:
    self._bridge.reset(1)
    self._bridge.send_events([{"sleep": 1.3}])
    snap = self._bridge.save_snapshot()
    st_saved = self._bridge.get_state()

    self._bridge.send_skill("walk_to", col=0)
    self.assertNotEqual(
        self._bridge.get_state()["kid"]["x"], st_saved["kid"]["x"]
    )

    self._bridge.load_snapshot(snap)
    self.assertEqual(
        self._bridge.get_state()["kid"]["x"], st_saved["kid"]["x"]
    )

  def test_simple_agent_runs_with_dummy_policy(self) -> None:
    self._bridge.reset(1)
    dummy = _DummyStudentPolicy()
    with self._bridge.accelerated_sleep():
      result = simple_agent.run_episode(
          self._bridge,
          max_steps=8,
          student_policy=dummy,
          student_margin=0.0,
          use_quicksave=False,
      )
    self.assertEqual(result["start_level"], 1)
    self.assertEqual(result["api_calls"], 0)
    self.assertGreater(result["motor_steps"], 0)

  def test_level_1_clear_with_student_mlp_zero_llm(self) -> None:
    weights_path = (
        Path(__file__).resolve().parents[1] / "models" / "student_mlp.json"
    )
    if not weights_path.is_file():
      self.skipTest(f"Optional student weights missing: {weights_path}")

    self._bridge.reset(1)
    t0 = time.perf_counter()
    with self._bridge.accelerated_sleep():
      summary = simple_agent.run_episode(
          self._bridge,
          max_turns=180,
          max_steps=180,
          student_weights=weights_path,
          student_margin=0.0,
          use_quicksave=True,
      )
    wall_s = time.perf_counter() - t0
    logging.info(
        "Headless Level 1 episode summary (wall=%.3fs): %s", wall_s, summary
    )
    print(
        f"\n[SMOKE TEST] Level 1 cleared={summary['cleared']} | "
        f"wall={wall_s:.3f}s | steps={summary['motor_steps']} | "
        f"deaths={summary['deaths']} | api_calls={summary['api_calls']}"
    )

    self.assertEqual(summary["api_calls"], 0)
    self.assertTrue(summary["cleared"], f"Expected Level 1 clear: {summary}")
    self.assertLess(wall_s, 2.0)

  def test_standing_jump_waits_for_safe_chomper_phase_and_blind_sprint_stops_at_4tile_pit(
      self,
  ) -> None:
    # Synthetic Level 4 rm=22 chomper landing at col=4: phase=4 advances to phase=5 before UP+RIGHT.
    b = self._bridge
    raw = bytearray(3000)
    # Minimal tiles: col=1 floor(1), col=2 pit(0), col=3 floor(1), col=4 chomper(18)
    tiles = {1: (1, 0), 2: (0, 0), 3: (1, 0), 4: (18, 4)}
    phases = iter([4, 10, 11])
    cur_phase = 4

    def fake_tile_at(_raw: Any, _rm: int, _row: int, col: int) -> tuple[int, int]:
      if col == 4:
        return (18, cur_phase)
      return tiles.get(col, (1, 0))

    snap_template = {
        "raw": bytes(raw),
        "kid": {
            "room": 22,
            "col": 1,
            "row": 0,
            "x": 89,
            "y": 55,
            "dir": "R",
            "action": 0,
            "alive": True,
            "sword": 0,
            "charid": 0,
            "frame": 15,
            "fall_x": 0,
            "fall_y": 0,
            "curr_seq": 6563,
        },
        "links": {"left": 3, "right": 21, "up": 0, "down": 0},
    }
    observed_phases_at_up: list[int] = []

    def fake_step_ticks(n: int = 1) -> None:
      nonlocal cur_phase
      for _ in range(n):
        cur_phase = next(phases, 6)

    def fake_set_key(key: str, down: bool) -> None:
      if key == "UP" and down:
        observed_phases_at_up.append(cur_phase)

    with (
        mock.patch.object(b, "_snap", return_value=snap_template),
        mock.patch.object(b, "_tile_at", side_effect=fake_tile_at),
        mock.patch.object(b, "_wait_chomper_safe", return_value=(snap_template, 0)),
        mock.patch.object(b, "_step_ticks", side_effect=fake_step_ticks),
        mock.patch.object(b, "_set_key", side_effect=fake_set_key),
        mock.patch.object(b, "_release_all"),
        mock.patch.object(b, "_midair_grab_and_climb"),
        mock.patch.object(b, "_wait_true_idle", return_value=snap_template),
    ):
      st, rs = b._skill_standing_jump("R", timeout=2.0, fast=False)
    self.assertEqual((st, rs), ("ok", "jumped"))
    self.assertEqual(observed_phases_at_up, [10])

    # _skill_blind_sprint stops cleanly at pit_edge on a 4-tile pit (rm=13 c=5..8).
    sprint_tiles = {c: (0 if 5 <= c <= 8 else 1, 0) for c in range(10)}
    sprint_snap = {
        "raw": bytes(raw),
        "kid": {
            "room": 13,
            "col": 3,
            "row": 0,
            "x": 100,
            "y": 55,
            "dir": "R",
            "action": 1,
            "alive": True,
            "sword": 0,
            "charid": 0,
            "frame": 10,
            "fall_x": 0,
            "fall_y": 0,
            "curr_seq": 0,
        },
        "guard": {"room": 0, "alive": False, "hp": 0},
        "guard_full": {"room": 0, "alive": False, "hp": 0},
        "links": {"left": 12, "right": 0, "up": 11, "down": 20},
    }
    with (
        mock.patch.object(b, "_snap", return_value=sprint_snap),
        mock.patch.object(b, "_turn_to", return_value=sprint_snap),
        mock.patch.object(
            b,
            "_tile_at",
            side_effect=lambda _r, _rm, _row, c: sprint_tiles.get(c, (1, 0)),
        ),
        mock.patch.object(b, "_step_ticks"),
        mock.patch.object(b, "_set_key"),
        mock.patch.object(b, "_wait_true_idle", return_value=sprint_snap),
    ):
      bs_st, bs_rs = b._skill_blind_sprint("R", max_sec=2.0)
    self.assertEqual((bs_st, bs_rs), ("stopped", "pit_edge"))

    # _turn_to holds LEFTSHIFT when turning 180 deg right on the edge of a pit (rm=13 c=4 x=124 -> L).
    turn_keys: list[tuple[str, bool]] = []
    turn_pre = {
        "raw": bytes(raw),
        "kid": {
            "room": 13,
            "col": 4,
            "row": 0,
            "x": 124,
            "y": 55,
            "dir": "R",
            "action": 0,
            "alive": True,
        },
    }
    turn_post = {
        "raw": bytes(raw),
        "kid": {
            "room": 13,
            "col": 3,
            "row": 0,
            "x": 117,
            "y": 55,
            "dir": "L",
            "action": 0,
            "alive": True,
        },
    }
    with (
        mock.patch.object(b, "_snap", side_effect=[turn_pre, turn_pre, turn_post]),
        mock.patch.object(
            b,
            "_tile_at",
            side_effect=lambda _r, _rm, _row, c: (0, 0) if c == 5 else (1, 0),
        ),
        mock.patch.object(b, "_step_ticks"),
        mock.patch.object(b, "_set_key", side_effect=lambda k, d: turn_keys.append((k, d))),
    ):
      b._turn_to("L")
    self.assertEqual(
        turn_keys,
        [("LEFTSHIFT", True), ("LEFT", True), ("LEFT", False), ("LEFTSHIFT", False)],
    )

  def test_bigpillar_top_tile9_is_nonfloor_and_opening_gate_waits(self) -> None:
    """Verifies tile 9 non-floor mapping and _wait_opening_gate rising/closed behavior."""
    self.assertEqual(headless_env._TILE_CHARS[9], "_")
    self.assertEqual(headless_bridge._TILE_CHARS[9], "_")
    b = self._bridge
    raw = bytes(3000)

    with mock.patch.object(b, "_tile_at", return_value=(0, 0)):
      self.assertTrue(b._is_walk_hazard(raw, 10, 2, 6, 9))

    gate_snaps = [{"raw": raw, "kid": {"alive": True}} for _ in range(6)]
    bgs = iter([24, 48, 84, 114])
    with (
        mock.patch.object(b, "_snap", side_effect=gate_snaps),
        mock.patch.object(b, "_tile_at", side_effect=lambda *_: (4, next(bgs, 114))),
        mock.patch.object(b, "_step_ticks"),
    ):
      opened, waited = b._wait_opening_gate(18, 0, 1, timeout_s=1.0)
    self.assertTrue(opened)
    self.assertEqual(waited, 3)

    closed_snaps = [{"raw": raw, "kid": {"alive": True}} for _ in range(5)]
    with (
        mock.patch.object(b, "_snap", side_effect=closed_snaps),
        mock.patch.object(b, "_tile_at", return_value=(4, 0)),
        mock.patch.object(b, "_step_ticks"),
    ):
      opened_closed, waited_closed = b._wait_opening_gate(18, 0, 1, timeout_s=1.0)
    self.assertFalse(opened_closed)
    self.assertEqual(waited_closed, 3)

  def test_walk_to_post_turn_arrival_and_gate_oscillation(self) -> None:
    """Verifies post-turn target arrival stops walk_to and gate bounce triggers wall_hit."""
    b = self._bridge
    raw = bytes(3000)
    k_pre = {
        "room": 8,
        "col": 6,
        "row": 1,
        "x": 165,
        "y": 118,
        "dir": "R",
        "action": 1,
        "alive": True,
        "sword": 0,
        "charid": 0,
        "frame": 132,
        "fall_x": 0,
        "fall_y": 0,
        "curr_seq": 7919,
    }
    k_settled_at_7 = dict(k_pre, col=7, x=176, action=0, curr_seq=6563)
    snap_pre = {"raw": raw, "kid": k_pre, "links": {"left": 6, "right": 0}}
    snap_settled = {"raw": raw, "kid": k_settled_at_7, "links": {"left": 6, "right": 0}}

    with (
        mock.patch.object(
            b,
            "_snap",
            side_effect=[snap_pre, snap_pre, snap_settled],
        ),
        mock.patch.object(b, "_turn_to", return_value=snap_settled),
        mock.patch.object(b, "_tile_at", return_value=(15, 4)),
        mock.patch.object(b, "_is_walk_hazard", return_value=False),
        mock.patch.object(b, "_wait_true_idle", return_value=snap_pre),
        mock.patch.object(b, "_careful_step") as mock_step,
    ):
      st, rs = b._skill_walk_to(7, timeout=2.0, fast=True)
    self.assertEqual((st, rs), ("reached", "reached"))
    mock_step.assert_not_called()

    # Gate bounce oscillation (166 -> 162 -> 162) on closing gate (4, 80) stops with wall_hit.
    k_g0 = dict(k_pre, room=7, col=7, x=166, action=0, curr_seq=6563)
    k_g1 = dict(k_g0, x=162)
    s_g0 = {"raw": raw, "kid": k_g0, "links": {"left": 0, "right": 9}}
    s_g1 = {"raw": raw, "kid": k_g1, "links": {"left": 0, "right": 9}}
    snap_calls = {"n": 0}

    def gate_snap() -> dict[str, Any]:
      snap_calls["n"] += 1
      return s_g0 if snap_calls["n"] <= 4 else s_g1

    def gate_tiles(_r: Any, _rm: int, _row: int, c: int) -> tuple[int, int]:
      if c == 8:
        return (4, 80)
      return (1, 0)

    with (
        mock.patch.object(b, "_snap", side_effect=gate_snap),
        mock.patch.object(b, "_turn_to", return_value=s_g0),
        mock.patch.object(b, "_wait_opening_gate", return_value=(False, 3)),
        mock.patch.object(b, "_tile_at", side_effect=gate_tiles),
        mock.patch.object(b, "_is_walk_hazard", return_value=False),
        mock.patch.object(b, "_has_undrunk_potion_near", return_value=False),
        mock.patch.object(b, "_careful_step"),
        mock.patch.object(b, "_wait_true_idle", return_value=s_g1),
        mock.patch.object(b, "_wait_settled", return_value=s_g1),
        mock.patch.object(b, "_step_ticks"),
    ):
      st_g, rs_g = b._skill_walk_to(9, timeout=4.0, fast=False)
    self.assertEqual((st_g, rs_g), ("stopped", "wall_hit"))

  def test_send_skill_stops_immediately_on_level_advance(self) -> None:
    b = self._bridge
    b.reset(6)
    with mock.patch.object(
        b,
        "_skill_safe_hang_drop",
        side_effect=headless_bridge._LevelAdvanced,
    ):
      res = b.send_skill("safe_hang_drop", dir="L")
    self.assertTrue(res["ok"])
    self.assertEqual(res["status"], "ok")
    self.assertEqual(res["reason"], "level_cleared")
    self.assertIsNone(b._in_skill_level)

  def test_walk_to_stops_when_standing_against_closed_gate_right(self) -> None:
    b = self._bridge
    raw = bytes(3000)
    k_gate = {
        "room": 19,
        "col": 7,
        "row": 0,
        "x": 169,
        "y": 55,
        "dir": "R",
        "action": 0,
        "alive": True,
        "sword": 0,
        "charid": 0,
        "frame": 15,
        "fall_x": 1,
        "fall_y": 0,
        "curr_seq": 6563,
    }
    snap_gate = {
        "raw": raw,
        "kid": k_gate,
        "links": {"left": 12, "right": 14},
    }

    def tile_fn(_r: Any, _rm: int, _row: int, c: int) -> tuple[int, int]:
      if c == 7:
        return (4, 0)
      return (1, 0)

    with (
        mock.patch.object(b, "_snap", return_value=snap_gate),
        mock.patch.object(b, "_sheathe_if_drawn", return_value=snap_gate),
        mock.patch.object(b, "_tile_at", side_effect=tile_fn),
        mock.patch.object(b, "_is_walk_hazard", return_value=False),
        mock.patch.object(b, "_is_safe_border_drop", return_value=False),
    ):
      st, rs = b._skill_walk_to(10, timeout=4.0, fast=False)
    self.assertEqual((st, rs), ("stopped", "wall_blocked"))

  def test_walk_to_fast_waits_for_opening_gate(self) -> None:
    b = self._bridge
    raw = bytes(3000)
    k_start = {
        "room": 7, "col": 6, "row": 2, "x": 146, "y": 181, "dir": "L",
        "action": 0, "alive": True, "sword": 0, "charid": 0, "frame": 15,
        "fall_x": 1, "fall_y": 0, "curr_seq": 6563,
    }
    k_exit = dict(k_start, room=2, col=9, x=190)
    snap_start = {"raw": raw, "kid": k_start, "links": {"left": 2, "right": 9}}
    snap_exit = {"raw": raw, "kid": k_exit, "links": {"left": 1, "right": 7}}

    def tile_fn(_r: Any, _rm: int, _row: int, c: int) -> tuple[int, int]:
      return (4, 24) if c == 5 else (1, 0)

    with (
        mock.patch.object(b, "_snap", side_effect=[snap_start, snap_start, snap_exit]),
        mock.patch.object(b, "_sheathe_if_drawn", return_value=snap_start),
        mock.patch.object(b, "_turn_to", return_value=snap_start),
        mock.patch.object(b, "_step_ticks"),
        mock.patch.object(b, "_tile_at", side_effect=tile_fn),
        mock.patch.object(b, "_is_walk_hazard", return_value=False),
        mock.patch.object(b, "_is_safe_border_drop", return_value=False),
        mock.patch.object(b, "_wait_opening_gate", return_value=(True, 10)) as wait_gate,
    ):
      st, rs = b._skill_walk_to(-1, timeout=4.0, fast=True)
    self.assertEqual((st, rs), ("reached", "room_changed"))
    wait_gate.assert_called_once_with(7, 2, 5)

  def test_safe_hang_drop_row2_allows_two_story_to_row2_floor_with_hp(self) -> None:
    b = self._bridge
    raw = bytes(3000)
    k_start = {
        "room": 22, "col": 0, "row": 2, "x": 70, "y": 181, "dir": "R",
        "action": 0, "alive": True, "sword": 0, "charid": 0, "frame": 15,
        "fall_x": 1, "fall_y": 0, "curr_seq": 6563,
    }
    k_hung = {
        "room": 15, "col": 0, "row": 0, "x": 68, "y": 55, "dir": "R",
        "action": 2, "alive": True, "sword": 0, "charid": 0, "frame": 87,
        "fall_x": 0, "fall_y": 0, "curr_seq": 7000,
    }
    k_land = dict(k_hung, col=1, row=2, x=78, y=181, action=0)
    snap_start = {
        "raw": raw, "drawn_room": 22, "kid": k_start, "guard_full": {"alive": False},
        "have_sword": 1, "hitp_curr": 3, "is_feather_fall": 0,
        "links": {"left": 0, "right": 16, "up": 0, "down": 15},
    }
    snap_hung = dict(snap_start, drawn_room=15, kid=k_hung)
    snap_land = dict(snap_start, drawn_room=15, kid=k_land)

    def tile_fn(_r: Any, rm: int, row: int, col: int) -> tuple[int, int]:
      if rm == 22 and row == 2 and col == 1:
        return (0, 0)
      if rm == 15 and row in (0, 1) and col == 1:
        return (0, 0)
      return (1, 0)

    calls = {"n": 0}
    def snap_fn() -> dict[str, Any]:
      calls["n"] += 1
      if calls["n"] <= 3:
        return snap_start
      if calls["n"] <= 7:
        return snap_hung
      return snap_land

    with (
        mock.patch.object(b, "_snap", side_effect=snap_fn),
        mock.patch.object(b, "_sheathe_if_drawn", return_value=snap_start),
        mock.patch.object(b, "_turn_to", return_value=snap_start),
        mock.patch.object(b, "_step_ticks"),
        mock.patch.object(b, "_tile_at", side_effect=tile_fn),
        mock.patch.object(b, "_wait_settled", return_value=snap_land),
    ):
      st, rs = b._skill_safe_hang_drop("R", timeout=4.0)
    self.assertEqual((st, rs), ("ok", "dropped"))


if __name__ == "__main__":
  absltest.main()
