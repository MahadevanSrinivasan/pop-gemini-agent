"""Deterministic unit tests for pop_agent.simple_agent."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from pop_agent import simple_agent
from pop_agent.recorder import BackgroundFrameRecorder, _stamp_hud
from pop_agent.simple_agent import SimpleFogMap, _dst_has_entry_pit, available_goals, next_step, run_episode


def _state(
    room: int = 1,
    col: int = 4,
    row: int = 2,
    level: int = 1,
    alive: bool = True,
    have_sword: int = 0,
    sword_drawn: int = 0,
    hitp_curr: int = 3,
    hitp_max: int = 3,
    grid: list[str] | None = None,
    links: dict[str, int] | None = None,
    gates: list[dict[str, object]] | None = None,
    guard: dict[str, object] | None = None,
    left_edge_col: str = "",
    right_edge_col: str = "",
    above_bottom_row: str = "",
    below_top_row: str = "..........",
    is_feather_fall: int = 0,
) -> dict[str, object]:
  """Builds a synthetic SDLPoP /state payload for unit tests."""
  default_grid = ["W_________", "..........", "W........W"]
  g = grid or default_grid
  return {
      "ok": True,
      "level": level,
      "drawn_room": room,
      "have_sword": have_sword,
      "hitp_curr": hitp_curr,
      "hitp_max": hitp_max,
      "is_feather_fall": is_feather_fall,
      "kid": {
          "room": room, "col": col, "row": row, "x": 58 + col * 14, "y": 181,
          "dir": "R", "alive": alive, "sword": sword_drawn,
      },
      "guard": guard or {"room": 0, "col": 0, "row": 0, "x": 0, "hp": 0, "alive": False},
      "room_links": links or {"left": 0, "right": 0, "up": 0, "down": 0},
      "left_edge_col": left_edge_col,
      "right_edge_col": right_edge_col,
      "above_bottom_row": above_bottom_row,
      "below_top_row": below_top_row,
      "grid": g,
      "grid_overlay": g,
      "gates": gates or [],
  }


class SimpleAgentTest(parameterized.TestCase):
  """Tests for SimpleFogMap, Dijkstra planner, and closed-loop run_episode."""

  def test_fog_map_discovery_blocks_buttons_bfs_and_to_dict(self) -> None:
    fog = SimpleFogMap()
    s1 = _state(
        room=1, col=4, row=0,
        grid=["W.._......", ".._.......", "WW_WWWWWWW"],
        links={"left": 0, "right": 2, "up": 0, "down": 6},
    )
    s2 = _state(
        room=2, col=1, row=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 1, "right": 3, "up": 0, "down": 0},
    )
    s3 = _state(
        room=3, col=1, row=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 2, "right": 9, "up": 0, "down": 0},
        guard={"room": 3, "row": 1, "col": 6, "x": 142, "hp": 3, "alive": True},
    )
    fog.observe(s1)
    fog.observe(s2)
    fog.observe(s3)
    self.assertEqual(fog.visit_counts, {1: 1, 2: 1, 3: 1})
    self.assertEqual(fog.guard_rooms, [3])

    # Unarmed in room 2: must NOT route into guard room 3; goes toward unexplored down from rm1 -> LEFT.
    self.assertEqual(fog.recommended_exit_dir(s2), "LEFT")
    # Once rm6 is explored (dead end), armed in rm2 backtracks toward guard room 3 (unexplored rm9) -> RIGHT.
    fog.observe(_state(room=6, col=2, row=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"up": 1}))
    self.assertEqual(fog.recommended_exit_dir({**s2, "have_sword": 1}), "RIGHT")

    # Blocked exits and button tracking.
    fog.blocked_exits.add((1, 0, "right"))
    self.assertEqual(fog.open_exit_rows(1, "right"), [1])
    fog.blocked_exits.add((1, 1, "right"))
    self.assertEqual(fog.open_exit_rows(1, "right"), [])
    fog.record_button_pressed(9, 0, 0, opened_gate=False)
    self.assertIn((9, 0, 0), fog.pressed_buttons)
    self.assertIn((9, 0, 0), fog.noop_buttons)
    fog.record_button_pressed(9, 0, 1, opened_gate=True)
    self.assertNotIn((9, 0, 1), fog.noop_buttons)

    exported = fog.to_dict()
    self.assertEqual(exported["visited_rooms"], [1, 2, 3, 6])
    self.assertEqual(exported["guard_rooms"], [3])
    self.assertEqual(exported["blocked_exits"], [[1, 0, "right"], [1, 1, "right"]])
    self.assertEqual(exported["noop_buttons"], [[9, 0, 0]])
    fog.reset_dynamic_state()
    self.assertEqual(fog.pressed_buttons, set())
    self.assertEqual(fog.noop_buttons, set())
    self.assertEqual(fog.blocked_exits, set())
    self.assertEqual(fog.guard_rooms, [3])

  def test_fog_map_prefers_sword_when_unarmed_and_open_exit_when_armed(self) -> None:
    fog = SimpleFogMap()
    s6 = _state(
        room=6, col=4, row=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 9, "right": 15, "up": 1, "down": 0},
    )
    s15 = _state(
        room=15, col=1, row=1,
        grid=["WWWWWWWWWW", "......S...", "WWWWWWWWWW"],
        links={"left": 6, "right": 0, "up": 0, "down": 0},
    )
    s9 = _state(
        room=9, col=1, row=1,
        grid=["B________W", "P.TEET...W", "WWWWWWWWWW"],
        links={"left": 6, "right": 0, "up": 0, "down": 0},
        gates=[{"row": 1, "col": 3, "tile_id": 16, "type": "exit_door", "is_open": True}],
    )
    fog.observe(s6)
    fog.observe(s15)
    self.assertEqual(fog.recommended_exit_dir(s6), "RIGHT")
    fog.observe(s9)
    self.assertEqual(fog.recommended_exit_dir({**s6, "have_sword": 1}), "LEFT")

  @parameterized.named_parameters(
      dict(
          testcase_name="room1_drop",
          state_kw=dict(
              room=1, col=4, row=0,
              grid=["W.._......", "W.........", "WWWWWWWWWW"],
              links={"left": 0, "right": 0, "up": 0, "down": 0},
          ),
          goal="GO_DOWN",
          override_grid=["W.._......", "W......S..", "WWWWWWWWWW"],
          expected_goal="PICKUP_SWORD",
          expected_step=("safe_hang_drop", {"dir": "L"}),
      ),
      dict(
          testcase_name="room2_boundary_ledge_climb_left",
          state_kw=dict(
              room=2, col=0, row=1,
              grid=["_WWWWWWWWW", "..........", "WWWWWWWWWW"],
              links={"left": 6, "right": 0, "up": 0, "down": 0},
              left_edge_col=".WW",
          ),
          expected_goal="GO_LEFT",
          expected_step=("climb_ledge", {"dir": "L"}),
      ),
      dict(
          testcase_name="room6_spike_jump",
          state_kw=dict(
              room=6, col=2, row=1,
              grid=["WWWWWWWWWW", "...s.S....", "WWWWWWWWWW"],
          ),
          expected_goal="PICKUP_SWORD",
          expected_step=("standing_jump", {"dir": "R"}),
      ),
      dict(
          testcase_name="room8_open_gate_gap_jump",
          state_kw=dict(
              room=8, col=4, row=0, have_sword=1,
              grid=["__B.PL_PTO", "T.P.P__WWW", "WWWLP..P.W"],
              links={"left": 20, "right": 6, "up": 0, "down": 0},
              gates=[{"row": 0, "col": 9, "tile_id": 4, "type": "gate", "is_open": True}],
          ),
          expected_goal="GO_RIGHT",
          expected_step=("standing_jump", {"dir": "R"}),
      ),
      dict(
          testcase_name="room15_sword_pickup",
          state_kw=dict(
              room=15, col=6, row=1,
              grid=["WWWWWWWWWW", "......S...", "WWWWWWWWWW"],
          ),
          expected_goal="PICKUP_SWORD",
          expected_step=("pickup", {}),
      ),
      dict(
          testcase_name="room9_exit_door",
          state_kw=dict(
              room=9, col=1, row=1, have_sword=1,
              grid=["WWWWWWWWWW", "..TEET....", "WWWWWWWWWW"],
              gates=[
                  {"row": 1, "col": 3, "tile_id": 16, "type": "exit_door", "is_open": True},
                  {"row": 1, "col": 4, "tile_id": 17, "type": "exit_door", "is_open": True},
              ],
          ),
          expected_goal="ENTER_EXIT_DOOR",
          expected_step=("enter_exit_door", {"col": 3}),
      ),
  )
  def test_dijkstra_key_level1_maneuvers(
      self,
      state_kw: dict[str, object],
      expected_goal: str,
      expected_step: tuple[str, dict[str, object]],
      goal: str = "",
      override_grid: list[str] | None = None,
  ) -> None:
    del goal
    if override_grid is not None:
      state_kw = {**state_kw, "grid": override_grid}
    st = _state(**state_kw)
    goals = available_goals(st)
    self.assertIn(expected_goal, goals)
    self.assertEqual(next_step(st, expected_goal), expected_step)

  def test_room3_unarmed_flee_vs_armed_fight(self) -> None:
    grid = ["WWWWWWWWWW", "..........", "WWWWWWWWWW"]
    links = {"left": 2, "right": 9, "up": 0, "down": 0}
    guard = {"room": 3, "row": 1, "col": 6, "x": 142, "hp": 3, "alive": True}
    st_unarmed = _state(room=3, col=3, row=1, have_sword=0, grid=grid, links=links, guard=guard)
    self.assertEqual(list(available_goals(st_unarmed)), ["FLEE_GUARD"])
    self.assertEqual(next_step(st_unarmed, "FLEE_GUARD"), ("walk_to", {"col": -1}))

    st_armed = _state(room=3, col=3, row=1, have_sword=1, sword_drawn=2, grid=grid, links=links, guard=guard)
    self.assertEqual(list(available_goals(st_armed)), ["FIGHT_GUARD"])
    self.assertEqual(next_step(st_armed, "FIGHT_GUARD"), ("fight_guard", {"max_sec": 25.0}))

  def test_run_episode_mock_end_to_end_with_retry_and_map_out(self) -> None:
    s_rm3_fight = _state(
        room=3, col=4, row=1, have_sword=1, sword_drawn=2,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 2, "right": 9, "up": 0, "down": 0},
        guard={"room": 3, "row": 1, "col": 6, "x": 142, "hp": 3, "alive": True},
    )
    s_rm3_after_fight = _state(
        room=3, col=5, row=1, have_sword=1, sword_drawn=2,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 2, "right": 9, "up": 0, "down": 0},
        guard={"room": 3, "row": 1, "col": 6, "x": 142, "hp": 0, "alive": False},
    )
    s_rm9_exit = _state(
        room=9, col=1, row=1, have_sword=1, sword_drawn=0,
        grid=["WWWWWWWWWW", "..TEET....", "WWWWWWWWWW"],
        links={"left": 3, "right": 0, "up": 0, "down": 0},
        gates=[{"row": 1, "col": 3, "tile_id": 16, "type": "exit_door", "is_open": True}],
    )
    s_cleared = _state(room=9, col=3, row=1, level=2, have_sword=1)

    bridge = mock.MagicMock()
    bridge.base_url = "http://localhost:8765"
    bridge.get_state.side_effect = [
        s_rm3_fight,
        s_rm3_after_fight,              # step 1: FIGHT_GUARD (1 option -> 0 API calls)
        s_rm9_exit, s_rm9_exit,         # step 2: GO_RIGHT + 0.18s room-transition settle re-poll
        s_cleared,                      # step 3: ENTER_EXIT_DOOR (GO_LEFT masked -> 0 API calls)
    ]
    bridge.send_skill.side_effect = [
        {"status": "ok", "reason": "guard_defeated"},
        {"status": "ok", "reason": "crossed_right", "room_changed": True},
        {"status": "reached", "reason": "reached"},
    ]
    bridge.send_macro.return_value = {"status": "ok"}

    client = mock.MagicMock()
    client.decisions.create.side_effect = [
        RuntimeError("transient"),
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_RIGHT", confidence=0.98, probabilities={})}),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
      map_path = Path(tmpdir) / "map.json"
      with mock.patch("pop_agent.simple_agent.time.sleep") as mock_sleep:
        summary = run_episode(bridge, client=client, max_turns=10, map_out=map_path)

      self.assertTrue(summary["cleared"])
      self.assertEqual(summary["turns"], 3)
      self.assertEqual(summary["motor_steps"], 3)
      self.assertEqual(summary["api_calls"], 2)  # 1 transient failure + 1 choice (turn 1 & turn 3 short-circuited)
      self.assertEqual(summary["deaths"], 0)
      self.assertEqual(summary["guards_defeated"], 1)
      self.assertEqual(summary["visited_rooms"], [3, 9])
      self.assertEqual(client.decisions.create.call_count, 2)
      self.assertIn(mock.call(0.18), mock_sleep.call_args_list)
      bridge.send_macro.assert_called_once_with("sheathe")  # only after guard defeated
      self.assertTrue(map_path.is_file())
      self.assertEqual(json.loads(map_path.read_text())["visited_rooms"], [3, 9])

  def test_standing_on_sword_short_circuits_and_approach_history(self) -> None:
    s_approach = _state(
        room=15, col=5, row=2, have_sword=0,
        grid=["WWWWWWWWWW", "..........", "__S......."],
        links={"left": 0, "right": 0, "up": 0, "down": 1},
    )
    s_on_sword = _state(
        room=15, col=2, row=2, have_sword=0,
        grid=["WWWWWWWWWW", "..........", "__S......."],
        links={"left": 0, "right": 0, "up": 0, "down": 1},
    )
    goals_on = available_goals(s_on_sword)
    self.assertEqual(list(goals_on), ["PICKUP_SWORD"])
    self.assertIn("NOW!", goals_on["PICKUP_SWORD"])
    self.assertEqual(next_step(s_on_sword, "PICKUP_SWORD"), ("pickup", {}))

    s_after = _state(
        room=15, col=2, row=2, have_sword=1,
        grid=["WWWWWWWWWW", "..........", "__........"],
        links={"left": 0, "right": 0, "up": 0, "down": 1},
    )
    s_cleared = _state(room=1, col=2, row=0, level=2, have_sword=1)
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_approach,
        s_on_sword,
        s_after,
        s_cleared,
    ]
    bridge.send_skill.return_value = {"status": "reached", "reason": "reached"}
    bridge.send_macro.return_value = {"status": "ok"}
    client = mock.MagicMock()
    client.decisions.create.return_value = SimpleNamespace(
        answers={"goal": SimpleNamespace(choice="PICKUP_SWORD", confidence=0.99, probabilities={})}
    )
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(bridge, client=client, max_turns=3)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["have_sword_end"], 1)
    self.assertEqual(summary["motor_steps"], 3)
    self.assertEqual(summary["api_calls"], 1)
    self.assertEqual(client.decisions.create.call_count, 1)  # Committed PICKUP_SWORD executed walk_to + pickup
    bridge.send_macro.assert_called_once_with("pickup")

  def test_armed_bfs_prefers_guard_room_dead_end_avoided_and_wall_safe_standing_jump(self) -> None:
    fog = SimpleFogMap()
    fog.observe(_state(room=15, col=5, row=2, have_sword=1, grid=["P____P....", "P____PTT.P", "W.SXDP_WWW"], above_bottom_row="P____WWWWW", links={"left": 0, "right": 12, "up": 22, "down": 10}))
    fog.observe(_state(room=12, col=3, row=0, have_sword=1, grid=[".LLB__.P.O", "P..W__....", "WWWWs_WWWW"], links={"left": 15, "right": 3, "up": 0, "down": 0}, right_edge_col="..."))
    fog.observe(_state(room=3, col=1, row=1, have_sword=0, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 12, "right": 9, "up": 0, "down": 0}, guard={"room": 3, "row": 1, "col": 6, "x": 142, "alive": True, "hp": 3}))
    self.assertEqual(fog.recommended_exit_dir(_state(room=15, have_sword=1)), "RIGHT")  # goes to rm3 guard before rm10 down

    st_rm12 = _state(room=12, col=3, row=0, have_sword=1, grid=[".__B__.P.O", "PDDW__WWWW", "WWWWs_WWWW"], links={"left": 15, "right": 0, "up": 0, "down": 0})
    self.assertEqual(next_step(st_rm12, "GO_LEFT", fog), ("safe_hang_drop", {"dir": "L"}))  # drops to row 1, avoids rm15 row 0 dead-end

    # Room 2 col 9 row 1 unarmed fleeing rm3 must still reach rm6 row 0 even when rm6 row 1 is walls.
    fog.observe(_state(room=6, col=8, row=0, have_sword=0, grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWssWWWWW"], links={"left": 8, "right": 2, "up": 5, "down": 0}))
    st_rm2 = _state(room=2, col=9, row=1, have_sword=0, grid=["__WWWW__WW", "T.PT.PD.P.", "WWWWWWWWWW"], left_edge_col="PWW", right_edge_col="WPW", links={"left": 6, "right": 3, "up": 0, "down": 0})
    self.assertIn("GO_LEFT", available_goals(st_rm2, fog))

    st_rm8 = _state(room=8, col=2, row=1, have_sword=1, grid=["WWWWWWWWWW", "T.P__P....", "WWWWWWWWWW"], left_edge_col="WWW", links={"left": 7, "right": 6, "up": 0, "down": 0})
    self.assertEqual(next_step(st_rm8, "GO_RIGHT"), ("standing_jump", {"dir": "R"}))

    # _exec standing_jump facing loose floor 'L' must step to edge + send_events without calling send_skill.
    from pop_agent.simple_agent import _exec
    bridge = mock.MagicMock()
    st_loose = _state(room=8, col=2, row=1, grid=["______B..G", "TT.L_.PB.W", "WWW__WWWWW"])
    st_loose["kid"]["x"] = 95  # (95 - 58) % 14 = 9 >= 8 (already at right edge)
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      self.assertEqual(_exec(bridge, "standing_jump", {"dir": "R"}, st_loose), "ok:jumped")
    bridge.send_skill.assert_not_called()
    bridge.send_events.assert_called_once()

    # Open timed gate in rm7 when armed prioritizes RIGHT even if rm8 was already seen.
    fog.observe(_state(room=7, col=2, row=0, have_sword=1, grid=["__B.PLLPTO", "T.P.P__WWW", "WWW_P..P.W"], links={"left": 20, "right": 8, "up": 17, "down": 14}, gates=[{"row": 0, "col": 9, "tile_id": 4, "type": "gate", "is_open": True}]))
    fog.observe(_state(room=8, col=0, row=0, have_sword=1, grid=["______B..G", "TT.L_.PB.W", "WWW__WWWWW"], links={"left": 7, "right": 6, "up": 21, "down": 11}))
    self.assertEqual(fog.recommended_exit_dir(_state(room=7, have_sword=1)), "RIGHT")

    # Border col=-1 with closed gate G and 0 < kx < 72 allows GO_LEFT retreat (even when kx=60).
    st_border_g = _state(room=8, col=-1, row=0, have_sword=1, grid=["______B..G", "TT.L_.PB.W", "WWW__WWWWW"], left_edge_col="GWW", links={"left": 7, "right": 6, "up": 21, "down": 11})
    st_border_g["kid"]["x"] = 60
    self.assertEqual(next_step(st_border_g, "GO_LEFT"), ("walk_to", {"col": -1}))

    # Room 7 col=7 jumping left over LL with right_edge_col='_' avoids running_jump border backup.
    st_rm7_lj = _state(room=7, col=7, row=0, have_sword=1, grid=["__B.PLLPTO", "T.P.P__WWW", "WWW_P..P.W"], right_edge_col="_TW", links={"left": 20, "right": 8, "up": 17, "down": 14})
    self.assertEqual(next_step(st_rm7_lj, "PRESS_BUTTON"), ("standing_jump", {"dir": "L"}))

    # Closed border gate 'G' in left_edge_col/right_edge_col unsuppresses already-pressed button.
    fog_btn = SimpleFogMap()
    fog_btn.record_button_pressed(6, 0, 2, opened_gate=True)
    st_rm6_g = _state(room=6, col=8, row=0, have_sword=0, grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWssWWWWW"], left_edge_col="GWW", links={"left": 8, "right": 2, "up": 5, "down": 0})
    self.assertIn("PRESS_BUTTON", available_goals(st_rm6_g, fog_btn))

    # Multi-button room 8 prefers unpressed (1, 7) over already-pressed (0, 6) at start.
    fog_mbtn = SimpleFogMap()
    fog_mbtn.record_button_pressed(8, 0, 6, opened_gate=True)
    st_rm8_mb = _state(room=8, col=6, row=0, have_sword=0, grid=["______B..O", "TT.L_.PB.W", "WWW__WWWWW"], left_edge_col="GWW", links={"left": 7, "right": 6, "up": 21, "down": 11}, gates=[{"row": 0, "col": 9, "tile_id": 4, "type": "gate", "is_open": True}])
    self.assertEqual(next_step(st_rm8_mb, "PRESS_BUTTON", fog_mbtn), ("safe_hang_drop", {"dir": "L"}))

    # Blocked exit in room 6 unsuppresses already-pressed button even when left_edge_col reads 'OWW'.
    fog_blk = SimpleFogMap()
    fog_blk.record_button_pressed(6, 0, 2, opened_gate=True)
    fog_blk.blocked_exits.add((6, 0, "left"))
    st_rm6_o = _state(room=6, col=0, row=0, have_sword=0, grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWssWWWWW"], left_edge_col="OWW", links={"left": 8, "right": 2, "up": 5, "down": 0})
    self.assertIn("PRESS_BUTTON", available_goals(st_rm6_o, fog_blk))
    self.assertEqual(next_step(st_rm6_o, "PRESS_BUTTON", fog_blk), ("walk_to", {"col": 2}))

    # Room 8 closed gate still picks standing_jump (not running_jump) across (1,4)_ + (1,3)L.
    st_rm8_cl = _state(room=8, col=5, row=1, have_sword=0, grid=["______B..G", "TT.L_.PB.W", "WWW__WWWWW"], left_edge_col="OWW", links={"left": 7, "right": 6, "up": 21, "down": 11}, gates=[{"row": 0, "col": 9, "tile_id": 4, "type": "gate", "is_open": False}])
    self.assertEqual(next_step(st_rm8_cl, "GO_LEFT"), ("standing_jump", {"dir": "L"}))

    # Room 12 col=3 row=0 uses loose_drop through (0,2)L to reach row 1 GO_LEFT when rm15 row 0 is dead.
    fog_r12 = SimpleFogMap()
    fog_r12.observe(_state(room=15, col=5, row=1, have_sword=0, grid=["P____P....", "P____PTT.P", "W..XDP_WWW"], links={"left": 0, "right": 12, "up": 22, "down": 10}, above_bottom_row="P____WWWWW"))
    st_r12 = _state(room=12, col=3, row=0, have_sword=0, grid=[".LLB__.P.O", "P..W__WWWW", "WWWWs_WWWW"], left_edge_col=".PW", right_edge_col="_TW", links={"left": 15, "right": 20, "up": 16, "down": 19})
    self.assertIn("GO_LEFT", available_goals(st_r12, fog_r12))
    self.assertEqual(next_step(st_r12, "GO_LEFT", fog_r12), ("walk_to", {"col": 2}))

    # reset_dynamic_state restores previously seen swords and live guards after restart_level.
    fog_rst = SimpleFogMap()
    fog_rst.observe(_state(room=15, col=2, row=2, have_sword=0, grid=["P____P....", "P____PTT.P", "W.SDPP_WWW"], links={"left": 0, "right": 12, "up": 22, "down": 10}))
    fog_rst.observe(_state(room=15, col=2, row=2, have_sword=1, grid=["P____P....", "P____PTT.P", "W.SDPP_WWW"], links={"left": 0, "right": 12, "up": 22, "down": 10}))
    self.assertEqual(fog_rst.rooms[15]["swords"], [])
    fog_rst.reset_dynamic_state()
    self.assertEqual(fog_rst.rooms[15]["swords"], [(2, 2)])

  def test_run_episode_blocked_step_reset_keeps_goal_names(self) -> None:
    s_btn = _state(room=7, col=2, row=0, have_sword=1, grid=["__B.PLLPTO", "T.P.P__WWW", "WWW_P..P.W"], links={"left": 20, "right": 8, "up": 0, "down": 0})
    s_done = _state(room=7, col=2, row=0, level=2, have_sword=1)
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [s_btn, s_btn, s_done]
    bridge.send_skill.return_value = {"status": "failed", "reason": "stuck"}
    client = mock.MagicMock()
    client.decisions.create.return_value = SimpleNamespace(answers={"goal": SimpleNamespace(choice="PRESS_BUTTON", confidence=0.9, probabilities={})})
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(bridge, client=client, max_turns=2)
    self.assertTrue(summary["cleared"])

  def test_room_transition_settle_on_room_changed_flag(self) -> None:
    s_rm1 = _state(room=1, col=9, row=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"right": 2})
    s_stale_col = _state(room=2, col=9, row=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 1, "right": 3})
    s_settled = _state(room=2, col=0, row=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 1, "right": 3})
    s_done = _state(room=3, col=0, row=1, level=2)
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [s_rm1, s_stale_col, s_settled, s_done, s_done]
    bridge.send_skill.side_effect = [
        {"status": "ok", "reason": "crossed_right", "room_changed": True},
        {"status": "ok", "reason": "crossed_right", "room_changed": True},
    ]
    client = mock.MagicMock()
    client.decisions.create.return_value = SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_RIGHT", confidence=0.99, probabilities={})})
    with mock.patch("pop_agent.simple_agent.time.sleep") as mock_sleep:
      summary = run_episode(bridge, client=client, max_steps=5)
    self.assertTrue(summary["cleared"])
    self.assertIn(mock.call(0.18), mock_sleep.call_args_list)
    self.assertEqual(summary["visited_rooms"], [1, 2])
    self.assertEqual(summary["api_calls"], 0)  # rm1 has only GO_RIGHT, rm2 masks GO_LEFT U-turn leaving only GO_RIGHT

  def test_commit_per_room_multi_step_and_stops_on_two_noops(self) -> None:
    s_start = _state(room=6, col=8, row=0, grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWWWWWWWW"], links={"left": 8, "right": 2})
    s_at_gap = _state(room=6, col=4, row=0, grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWWWWWWWW"], links={"left": 8, "right": 2})
    s_on_btn = _state(
        room=6, col=2, row=0, grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWWWWWWWW"],
        links={"left": 8, "right": 2},
        gates=[{"row": 0, "col": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    s_rm8_done = _state(room=8, col=9, row=0, level=2)
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [s_start, s_at_gap, s_on_btn, s_rm8_done]
    bridge.send_skill.side_effect = [
        {"status": "reached", "reason": "reached"},
        {"status": "ok", "reason": "jumped"},
        {"status": "ok", "reason": "crossed_left", "room_changed": True},
    ]
    client = mock.MagicMock()
    client.decisions.create.side_effect = [
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="PRESS_BUTTON", confidence=0.99, probabilities={})}),
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_LEFT", confidence=0.99, probabilities={})}),
    ]
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(bridge, client=client, max_steps=10)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["motor_steps"], 3)
    self.assertEqual(summary["api_calls"], 2)  # 1 API call for 2-step PRESS_BUTTON, 1 API call for GO_LEFT

    # 2 consecutive noop/timeout steps break commit cleanly.
    s_loop = _state(room=7, col=2, row=0, grid=["__B.PLLPTO", "T.P.P__WWW", "WWW_P..P.W"], links={"left": 20, "right": 8})
    s_loop_done = _state(room=7, col=2, row=0, level=2)
    bridge2 = mock.MagicMock()
    bridge2.get_state.side_effect = [s_loop, s_loop, s_loop, s_loop_done]
    bridge2.send_skill.side_effect = [
        {"status": "timeout", "reason": "timeout"},
        {"status": "timeout", "reason": "timeout"},
        {"status": "ok", "reason": "crossed_right"},
    ]
    client2 = mock.MagicMock()
    client2.decisions.create.side_effect = [
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_RIGHT", confidence=0.9, probabilities={})}),
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_RIGHT", confidence=0.9, probabilities={})}),
    ]
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary2 = run_episode(bridge2, client=client2, max_steps=5)
    self.assertTrue(summary2["cleared"])
    self.assertEqual(summary2["api_calls"], 2)

  def test_uturn_mask_blocks_ping_pong_unless_dead_end_or_bfs_backtrack(self) -> None:
    from pop_agent.simple_agent import _apply_uturn_mask
    fog = SimpleFogMap()
    s1 = _state(room=1, col=4, row=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"right": 2})
    s2 = _state(room=2, col=1, row=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 1, "right": 3})
    fog.observe(s1)
    fog.observe(s2)
    goals_rm2 = available_goals(s2, fog)
    self.assertEqual(set(_apply_uturn_mask(goals_rm2, s2, fog, entered_from=1)), {"GO_RIGHT"})

    # Dead-end room with only U-turn exit keeps it.
    s_dead = _state(room=14, col=1, row=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 2})
    fog.observe(s_dead)
    self.assertEqual(set(_apply_uturn_mask(available_goals(s_dead, fog), s_dead, fog, entered_from=2)), {"GO_LEFT"})

    # BFS backtrack after picking up sword keeps U-turn exit toward open exit door.
    s9 = _state(room=9, col=1, row=1, have_sword=1, grid=["WWWWWWWWWW", "..TEET....", "WWWWWWWWWW"], links={"right": 1}, gates=[{"row": 1, "col": 3, "tile_id": 16, "type": "exit_door", "is_open": True}])
    s15 = _state(room=15, col=2, row=1, have_sword=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 1, "down": 10})
    fog.observe(s9)
    fog.observe(s15)
    goals_rm15 = available_goals(s15, fog)
    self.assertEqual(fog.recommended_exit_dir(s15), "LEFT")
    self.assertIn("GO_LEFT", _apply_uturn_mask(goals_rm15, s15, fog, entered_from=1))

  def test_render_context_map_immediate_fight_guard_and_open_gate_uturn_fix(self) -> None:
    from pop_agent.simple_agent import _decide
    fog = SimpleFogMap()
    fog.observe(_state(room=8, col=6, row=0, have_sword=1, grid=["______B..O", "TT.L_.PB.W", "WWW__WWWWW"], links={"left": 7, "right": 6}))
    s6 = _state(
        room=6, col=0, row=0, have_sword=1,
        grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWWWWWWWW"],
        links={"left": 8, "right": 2},
        left_edge_col="OWW",
        gates=[{"row": 0, "col": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    fog.observe(s6)
    ctx_map = fog.render_context_map(6, [1, 2, 6, 8, 6])
    self.assertIn("recent_rooms: 1->2->6->8->6", ctx_map)
    self.assertIn("*rm6(v=1)[BTN]:ex[left->8,right->?UNVISITED]", ctx_map)
    self.assertEqual(fog.recommended_exit_dir(s6, entered_from=8), "RIGHT")

    client = mock.MagicMock()
    client.decisions.create.return_value = SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_RIGHT", confidence=0.9, probabilities={})})
    _decide(client, "gemini-decision-1", s6, {"GO_RIGHT": "Exit right", "PRESS_BUTTON": "Btn"}, fog, [], rm_t=1, entered_from=8, recent_rooms=[1, 2, 6, 8, 6])
    prompt_sent = client.decisions.create.call_args.kwargs["input"]
    self.assertIn("recent_rooms: 1->2->6->8->6", prompt_sent)
    self.assertIn("entered_from: 8", prompt_sent)
    self.assertIn("*rm6(v=1)[BTN]:ex[left->8,right->?UNVISITED]", prompt_sent)

    # Armed Kid with sword sheathed at col=0 on same row as guard at col=6 calls fight_guard IMMEDIATELY (never walk_to).
    st_rm3_sheathed = _state(
        room=3, col=0, row=1, have_sword=1, sword_drawn=0,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 2, "right": 9},
        guard={"room": 3, "row": 1, "col": 6, "x": 142, "hp": 3, "alive": True},
    )
    self.assertEqual(list(available_goals(st_rm3_sheathed)), ["FIGHT_GUARD"])
    self.assertEqual(next_step(st_rm3_sheathed, "FIGHT_GUARD"), ("fight_guard", {"max_sec": 25.0}))

  def test_visible_1story_step_drop_vs_invisible_safe_hang_drop(self) -> None:
    from pop_agent.simple_agent import _exec
    bridge = mock.MagicMock()
    bridge.send_skill.return_value = {"status": "ok", "reason": "dropped"}

    # Visible 1-story drop (row=1 -> row=2 solid non-spike floor) uses fast send_events step_drop.
    st_vis = _state(room=1, col=2, row=1, grid=["WWWWWWWWWW", "W.._......", "W........W"])
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      self.assertEqual(_exec(bridge, "safe_hang_drop", {"dir": "R"}, st_vis), "ok:step_drop")
    bridge.send_events.assert_called_once()
    bridge.send_skill.assert_not_called()

    # Invisible drop (row=2 into unvisited room below) MUST call send_skill('safe_hang_drop').
    bridge.reset_mock()
    fog = SimpleFogMap()
    st_invis = _state(room=1, col=7, row=2, grid=["WWWWWWWWWW", "..........", "WW......_W"], links={"down": 2}, below_top_row="..........")
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      self.assertEqual(_exec(bridge, "safe_hang_drop", {"dir": "R"}, st_invis, fog), "ok:dropped")
    bridge.send_skill.assert_called_once_with("safe_hang_drop", dir="R")
    bridge.send_events.assert_not_called()

    # Even if room below is visited, if below_top_row[pit_c] is '_' pit, MUST use safe_hang_drop.
    bridge.reset_mock()
    fog.observe(_state(room=2, col=4, row=0, grid=["__WWWW__WW", "..........", "WWWWWWWWWW"]))
    st_pit_below = _state(room=1, col=7, row=2, grid=["WWWWWWWWWW", "..........", "WW......_W"], links={"down": 2}, below_top_row="__WWWW__WW")
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      self.assertEqual(_exec(bridge, "safe_hang_drop", {"dir": "R"}, st_pit_below, fog), "ok:dropped")
    bridge.send_skill.assert_called_once_with("safe_hang_drop", dir="R")

  def test_climbable_dead_row_and_non_gate_wall_blocked_ignored(self) -> None:
    fog = SimpleFogMap()
    fog.observe(_state(room=12, col=3, row=0, grid=[".LLB__.P.O", "P..W__WWWW", "WWWWs_WWWW"], links={"left": 15, "right": 20}))
    st_r15 = _state(room=15, col=4, row=2, grid=["P____P....", "P____PTT.P", "W..XDP_WWW"], links={"right": 12}, right_edge_col=".PW")
    self.assertIn("GO_RIGHT", available_goals(st_r15, fog))

    # wall_blocked on open edge '.' must NOT permanently poison fog.blocked_exits.
    s_open = _state(room=7, col=1, row=1, grid=["__B.P_LPTG", "T.P.P__WWW", "WWW_PD.P.W"], links={"left": 20}, left_edge_col="_.W")
    s_done = _state(room=7, col=1, row=1, level=2)
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [s_open, s_open, s_done]
    bridge.send_skill.side_effect = [{"status": "stopped", "reason": "wall_blocked"}, {"status": "ok", "reason": "crossed_left"}]
    client = mock.MagicMock()
    client.decisions.create.return_value = SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_LEFT", confidence=0.9, probabilities={})})
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(bridge, client=client, max_steps=4, map_out=(p := Path(tempfile.mkdtemp()) / "m.json"))
    self.assertTrue(summary["cleared"])
    self.assertEqual(json.loads(p.read_text())["blocked_exits"], [])

  def test_persistent_map_memory_save_and_reload_resets_transient_state(self) -> None:
    fog = SimpleFogMap()
    fog.observe(_state(room=1, col=4, row=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"right": 2}))
    fog.observe(_state(room=2, col=4, row=1, grid=["WWWWWWWWWW", "....._....", "WWWWW_WWWW"], links={"left": 1, "right": 3, "down": 15}))
    fog.observe(_state(room=15, col=2, row=2, have_sword=0, grid=["WWWW_WWWWW", "...._.....", "W.SDPP_WWW"], links={"up": 2}))
    fog.observe(_state(room=15, col=2, row=2, have_sword=1, grid=["WWWW_WWWWW", "...._.....", "W.SDPP_WWW"], links={"up": 2}))
    fog.observe(_state(room=3, col=1, row=1, have_sword=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 2, "right": 9}, guard={"room": 3, "row": 1, "col": 5, "x": 128, "hp": 3, "alive": True}))
    fog.observe(_state(room=9, col=1, row=1, have_sword=1, grid=["WWWWWWWWWW", "..TEET....", "WWWWWWWWWW"], links={"left": 3}, gates=[{"row": 1, "col": 3, "tile_id": 16, "type": "exit_door", "is_open": True}]))
    fog.record_button_pressed(9, 0, 1, opened_gate=True)
    fog.fatal_pits.add((12, 2, "safe_hang_drop_R"))

    with tempfile.TemporaryDirectory() as tmpdir:
      mem_path = Path(tmpdir) / "level1_memory.json"
      fog.save(mem_path)
      reloaded = SimpleFogMap.load(mem_path)
      self.assertEqual(reloaded.sword_rooms, [15])
      self.assertEqual(reloaded.exit_rooms, [9])
      self.assertEqual(reloaded.guard_rooms, [3])
      self.assertEqual(reloaded.fatal_pits, {(12, 2, "safe_hang_drop_R")})
      self.assertEqual(reloaded.pressed_buttons, set())
      self.assertEqual(reloaded.noop_buttons, set())
      self.assertEqual(reloaded.visit_counts, {})
      self.assertFalse(reloaded.rooms[9]["exit_doors"][0][2])  # live exit gate starts closed
      self.assertEqual(reloaded.recommended_exit_dir(_state(room=2, row=1, have_sword=0)), "DOWN")
      self.assertEqual(reloaded.recommended_exit_dir(_state(room=2, row=1, have_sword=1)), "RIGHT")

      # Missing memory file cold-starts blank.
      self.assertEqual(SimpleFogMap.load(Path(tmpdir) / "missing.json").rooms, {})

  def test_already_at_col_on_button_with_closed_edge_gate_does_not_loop(self) -> None:
    s_btn = _state(
        room=8, col=6, row=0,
        grid=["______B..O", "TT.L_.PB.W", "WWW__WWWWW"],
        links={"left": 7, "right": 6},
        left_edge_col="GWW",
        gates=[{"row": 0, "col": 9, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    s_done = _state(room=8, col=6, row=0, level=2)
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [s_btn, s_btn, s_btn, s_done]
    bridge.send_skill.side_effect = [
        {"status": "reached", "reason": "already_at_col"},
        {"status": "reached", "reason": "reached"},
        {"status": "ok", "reason": "dropped"},
    ]
    client = mock.MagicMock()
    client.decisions.create.side_effect = [
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="PRESS_BUTTON", confidence=0.9, probabilities={})}),
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="PRESS_BUTTON", confidence=0.9, probabilities={})}),
    ]
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(bridge, client=client, max_steps=4)
    self.assertTrue(summary["cleared"])
    self.assertLessEqual(summary["motor_steps"], 3)

    # Gate-closing drop button 'b' (T_DROP_BUTTON) must NEVER be targeted as PRESS_BUTTON, and GO_LEFT jumps over L+b.
    fog_drop = SimpleFogMap()
    fog_drop.record_button_pressed(20, 1, 7, opened_gate=True)
    st_rm20 = _state(room=20, col=6, row=1, grid=["WWWWWWWWWW", "T.T.bL.B..", "WWWWW_WWWW"], left_edge_col="WOW", links={"left": 12, "right": 7})
    self.assertNotIn("PRESS_BUTTON", available_goals(st_rm20, fog_drop))
    self.assertEqual(next_step(st_rm20, "GO_LEFT", fog_drop), ("running_jump", {"dir": "L"}))

    # Room 12 col=6 over 2-tile pit '__' with open gate 'O' at col=9 uses two-tile standing_jump (cost 4 < 5) with ledge-grab.
    st_rm12_rj = _state(room=12, col=6, row=0, grid=[".__B__.P.O", "PDDW__WWWW", "WWWWs_WWWW"], right_edge_col="_TW", links={"left": 15, "right": 20})
    self.assertEqual(next_step(st_rm12_rj, "PRESS_BUTTON"), ("standing_jump", {"dir": "L"}))

    # Room 20 col=3 going right over 'b_' uses 2-tile standing_jump over BOTH 'b' and '_' instead of stepping on 'b'.
    st_rm20_r = _state(room=20, col=3, row=1, grid=["__________", "T.T.b_.B..", "WWWWW_WWWW"], right_edge_col="_TW", links={"left": 12, "right": 7})
    self.assertEqual(next_step(st_rm20_r, "GO_RIGHT"), ("standing_jump", {"dir": "R"}))

    # If walk_to during PICKUP_SWORD triggers LEFTSHIFT pickup (removing 'S' before have_sword flips), wait 1.6s & re-poll.
    s_pre = _state(room=15, col=4, row=2, have_sword=0, grid=["P____P....", "P____PTT.P", "W.SXDP_WWW"])
    s_mid = _state(room=15, col=2, row=2, have_sword=0, grid=["P____P....", "P____PTT.P", "W..XDP_WWW"])
    s_done = _state(room=15, col=2, row=2, have_sword=1, level=2, grid=["P____P....", "P____PTT.P", "W..XDP_WWW"])
    br_sw = mock.MagicMock()
    br_sw.get_state.side_effect = [s_pre, s_mid, s_done]
    br_sw.send_skill.return_value = {"status": "reached", "reason": "reached"}
    cl_sw = mock.MagicMock()
    cl_sw.decisions.create.return_value = SimpleNamespace(answers={"goal": SimpleNamespace(choice="PICKUP_SWORD", confidence=0.99, probabilities={})})
    with mock.patch("pop_agent.simple_agent.time.sleep") as m_slp:
      sum_sw = run_episode(br_sw, client=cl_sw, max_steps=2)
    self.assertTrue(sum_sw["cleared"])
    self.assertEqual(sum_sw["have_sword_end"], 1)
    self.assertIn(mock.call(1.6), m_slp.call_args_list)

  def test_border_col_neg1_no_vis1s_step_drop_and_blk_unmasks_uturn(self) -> None:
    from pop_agent.simple_agent import _exec
    # col=-1 must NOT hijack safe_hang_drop with raw send_events vis_1s.
    st_border = _state(room=20, col=-1, row=0, grid=["__________", "T.T.b_.B..", "WWWWW_WWWW"], left_edge_col="OWW", links={"left": 12, "right": 7})
    br_exec = mock.MagicMock()
    br_exec.send_skill.return_value = {"status": "ok", "reason": "dropped"}
    self.assertEqual(_exec(br_exec, "safe_hang_drop", {"dir": "R"}, st_border), "ok:dropped")
    br_exec.send_events.assert_not_called()
    br_exec.send_skill.assert_called_once_with("safe_hang_drop", dir="R")

    # Closed left gate 'G' at rm=20 c=-1 r=0 must not offer safe_hang_drop("R") over open left retreat.
    st_closed = _state(room=20, col=-1, row=0, grid=["__________", "T.T.b_.B..", "WWWWW_WWWW"], left_edge_col="GWW", links={"left": 12, "right": 7})
    st_closed["kid"]["x"] = 61
    self.assertEqual(set(available_goals(st_closed)), {"GO_LEFT"})

    # If forward safe_hang_drop("R") at col=-1 no-ops after entering from rm=12, blk unmasks GO_LEFT U-turn.
    s_12 = _state(room=12, col=8, row=0, grid=[".LLB__.P.O", "P..W__WWWW", "WWWWs_WWWW"], right_edge_col="_TW", links={"left": 15, "right": 20})
    s_20_a = _state(room=20, col=-1, row=0, grid=["__________", "T.T.b_.B..", "WWWWW_WWWW"], left_edge_col="OWW", links={"left": 12, "right": 7})
    s_20_b = _state(room=20, col=-1, row=0, grid=["__________", "T.T.b_.B..", "WWWWW_WWWW"], left_edge_col="OWW", links={"left": 12, "right": 7})
    s_done = _state(room=12, col=9, row=0, level=2)
    br = mock.MagicMock()
    br.get_state.side_effect = [s_12, s_20_a, s_20_a, s_20_a, s_done]
    br.send_skill.side_effect = [
        {"status": "reached", "reason": "room_changed"},
        {"status": "failed", "reason": "did_not_drop"},
    ]
    cl = mock.MagicMock()
    cl.decisions.create.side_effect = [
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_RIGHT", confidence=0.9, probabilities={})}),
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_RIGHT", confidence=0.9, probabilities={})}),
    ]
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(br, client=cl, max_steps=6)
    self.assertTrue(summary["cleared"])
    self.assertEqual(br.send_events.call_args_list[-1][0][0][0]["key"], "LEFT")

  def test_cross_room_button_and_timeout_arrival_not_poisoned_in_noop_buttons(self) -> None:
    # Room 6 button with gates=[] and timeout arrival on button (ppos != pos) must NOT poison noop_buttons.
    s_rm6_a = _state(room=6, col=1, row=0, grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWssWWWWW"], left_edge_col="OWW", links={"left": 8, "right": 2})
    s_rm6_b = _state(room=6, col=2, row=0, grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWssWWWWW"], left_edge_col="OWW", links={"left": 8, "right": 2})
    s_rm6_c = _state(room=6, col=0, row=0, grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWssWWWWW"], left_edge_col="GWW", links={"left": 8, "right": 2})
    s_done = _state(room=6, col=2, row=0, level=2)
    br = mock.MagicMock()
    br.get_state.side_effect = [s_rm6_a, s_rm6_b, s_rm6_c, s_done]
    br.send_skill.side_effect = [
        {"status": "timeout", "reason": "timeout"},
        {"status": "stopped", "reason": "wall_blocked"},
        {"status": "reached", "reason": "reached"},
    ]
    cl = mock.MagicMock()
    cl.decisions.create.side_effect = [
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="PRESS_BUTTON", confidence=0.9, probabilities={})}),
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_LEFT", confidence=0.9, probabilities={})}),
        SimpleNamespace(answers={"goal": SimpleNamespace(choice="PRESS_BUTTON", confidence=0.9, probabilities={})}),
    ]
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(br, client=cl, max_steps=6)
    self.assertTrue(summary["cleared"])
    self.assertEqual(br.send_skill.call_args_list[-1], mock.call("walk_to", col=2))

  def test_open_exit_rows_up_requires_walkable_floor_and_adjacent_ledge(self) -> None:
    fog = SimpleFogMap()
    # rm4 and rm19 have '_' in ceiling wall 'WWWWW_WWWW' / 'WWWWs_WWWW' with no adjacent ledge -> NOT climbable up.
    fog.observe(_state(room=4, col=1, row=1, grid=["WWWWW_WWWW", "PT.P___WWW", "WWWW.DDWWW"], above_bottom_row="WWWWW_WWWW", links={"left": 19, "right": 14, "up": 20}))
    fog.observe(_state(room=19, col=3, row=1, grid=["WWWWW_WWWW", "PTT.PsPT.P", "WWWWWWWWWW"], above_bottom_row="WWWWs_WWWW", links={"left": 10, "right": 4, "up": 12}))
    # rm10 has walkable 'D' under '_' flanked by 'P' ledge in above_bottom_row -> climbable up to rm15.
    fog.observe(_state(room=10, col=7, row=0, grid=["W__..PDP_W", "W__WWWWWDP", "WssWWWWWWW"], above_bottom_row="W..XDP_WWW", links={"right": 19, "up": 15}))
    self.assertEqual(fog.open_exit_rows(4, "up"), [])
    self.assertEqual(fog.open_exit_rows(19, "up"), [])
    self.assertEqual(fog.open_exit_rows(10, "up"), [0])

  def test_same_row_guard_across_pit_does_not_force_immediate_fight_guard(self) -> None:
    # Level 2 room 4: armed Kid at (1, 8) and guard at (1, 1) separated by 2-tile pit r1[7..8] == "__".
    st = _state(
        room=4, col=8, row=1, have_sword=1,
        grid=["W_________", "P..T.T.__.", "W_.P..PDDW"],
        links={"left": 6, "right": 5, "down": 10},
        guard={"room": 4, "row": 1, "col": 1, "x": 72, "hp": 3, "alive": True},
    )
    goals = available_goals(st)
    self.assertGreater(len(goals), 1)
    self.assertNotEqual(next_step(st, "FIGHT_GUARD"), ("fight_guard", {"max_sec": 25.0}))

  def test_two_row_hang_drop_allowed_when_bottom_floor_solid(self) -> None:
    fog = SimpleFogMap()
    # Level 2 rm1 has r0..r1 open at c=2..3 and solid 'D' at r2[2..3].
    fog.observe(_state(room=1, col=1, row=0, grid=["WP___P....", "WW__.PT.T.", "WWDDWWWWWW"], links={"right": 6, "up": 22}))
    st22 = _state(room=22, col=1, row=2, grid=["WWWWWWWWWW", ".P__WWWW..", "WP__WWWWWW"], below_top_row="WP___P....", links={"left": 11, "right": 3, "down": 1})
    fog.observe(st22)
    self.assertIn("GO_DOWN", available_goals(st22, fog))
    self.assertEqual(next_step(st22, "GO_DOWN", fog), ("safe_hang_drop", {"dir": "R"}))

    # Spikes at r1 and wall 'W' at r2 (Level 1 rm19) must remain blocked.
    fog19 = SimpleFogMap()
    fog19.observe(_state(room=19, col=3, row=1, grid=["WWWWW_WWWW", "PTT.PsPT.P", "WWWWWWWWWW"], links={"up": 12}))
    st12 = _state(room=12, col=4, row=2, grid=[".L_B__.P.O", "P.DW__WWWW", "WWWWs_WWWW"], below_top_row="WWWWW_WWWW", links={"down": 19})
    self.assertEqual(available_goals(st12, fog19), {})

  def test_open_exit_rows_up_includes_side_ledge_and_loose_ceiling_and_avoids_spike_island_jump(self) -> None:
    fog = SimpleFogMap()
    # Level 2 rm1 (side pillar next to '_') and rm6 (loose floor 'L' above '_') are open up exits.
    st1 = _state(room=1, col=1, row=0, grid=["WP___P....", "WW__.PT.T.", "WWDDWWWWWW"], above_bottom_row="WP__WWWWWW", links={"right": 6, "up": 22})
    fog.observe(st1)
    self.assertEqual(fog.open_exit_rows(1, "up"), [0])
    st6 = _state(room=6, col=1, row=0, grid=[".P__WWWWWW", ".P.sP_.T.P", "WWWWWDP+.W"], above_bottom_row="W.L.P+.WWW", links={"left": 1, "right": 4, "up": 3})
    fog.observe(st6)
    self.assertEqual(fog.open_exit_rows(6, "up"), [0])
    self.assertEqual(next_step(st6, "GO_UP", fog), ("climb_ledge", {"dir": "L"}))

    # Level 2 rm6 r1 c=6 -> c=4 (1-tile island next to spikes at c=3) prefers safe drop->climb around over standing_jump.
    st6_r1 = _state(room=6, col=6, row=1, grid=[".P__WWWWWW", ".P.sP_.T.P", "WWWWWDP+.W"], links={"left": 1, "right": 4, "up": 3})
    self.assertEqual(next_step(st6_r1, "GO_LEFT", fog), ("safe_hang_drop", {"dir": "L"}))

  def test_intra_room_side_ledge_climb_over_adjacent_pit(self) -> None:
    # Level 2 rm22 r=2 c=1 ('P') next to pit c=2 ('_') can climb up to r=1 c=1 ('P') and exit left to rm11.
    st22 = _state(room=22, col=1, row=2, grid=["WWWWWWWWWW", ".P__WWWW..", "WP__WWWWWW"], links={"left": 11, "right": 3, "down": 1}, left_edge_col="WPW")
    goals = available_goals(st22)
    self.assertIn("GO_LEFT", goals)
    self.assertEqual(next_step(st22, "GO_LEFT"), ("climb_ledge", {"dir": "L"}))

  def test_running_jump_clears_pit_and_closer_plate(self) -> None:
    # Level 2 rm18 r0: from c=7 ('B') exiting left to rm7 must walk to c=5 and running_jump over c=4..1 to avoid closer plate 'b' at c=2.
    st18 = _state(
        room=18, col=7, row=0, have_sword=1,
        grid=["P.bT_T.BPO", "WWWP_WWWWW", "P..PDP+.WW"],
        links={"left": 7, "right": 11},
        left_edge_col="OWP",
        gates=[{"row": 0, "col": 9, "tile_id": 4, "type": "gate", "bg": 44, "is_open": True}],
    )
    self.assertEqual(next_step(st18, "GO_LEFT"), ("walk_to", {"col": 5}))
    st18_at5 = _state(
        room=18, col=5, row=0, have_sword=1,
        grid=["P.bT_T.BPO", "WWWP_WWWWW", "P..PDP+.WW"],
        links={"left": 7, "right": 11},
        left_edge_col="OWP",
    )
    self.assertEqual(next_step(st18_at5, "GO_LEFT"), ("running_jump", {"dir": "L"}))

  def test_running_jump_drop_down_ledge_across_three_tile_pit(self) -> None:
    # Level 2 rm15: from r0 c=8..7 ('PD.'), running_jump(L) crosses 3-tile pit c=6..4 onto r1[4..3] ('.TT..__WWW') to exit left to rm16.
    st15_c8 = _state(
        room=15, col=8, row=0, have_sword=1,
        grid=["_______PD.", ".TT..__WWW", "WWWWW__WWW"],
        links={"left": 16, "right": 13, "up": 12, "down": 17},
        left_edge_col="_.W",
    )
    self.assertIn("GO_LEFT", available_goals(st15_c8))
    self.assertEqual(next_step(st15_c8, "GO_LEFT"), ("walk_to", {"col": 7}))
    st15_c7 = _state(
        room=15, col=7, row=0, have_sword=1,
        grid=["_______PD.", ".TT..__WWW", "WWWWW__WWW"],
        links={"left": 16, "right": 13, "up": 12, "down": 17},
        left_edge_col="_.W",
    )
    self.assertEqual(next_step(st15_c7, "GO_LEFT"), ("standing_jump", {"dir": "L"}))

    # Level 2 rm7: solid r1[5] below r0[5] must drop via safe_hang_drop even if guard stands at (1, 5), NEVER running_jump.
    st7_c6 = _state(
        room=7, col=6, row=0, have_sword=1,
        grid=["W_____...O", "P.T.T.P__W", "WWWWWWWs.P"],
        links={"left": 13, "right": 18},
        guard={"room": 7, "row": 1, "col": 5, "x": 135, "hp": 3, "alive": True},
    )
    self.assertEqual(next_step(st7_c6, "FIGHT_GUARD"), ("safe_hang_drop", {"dir": "L"}))

    # Room 13 r0 at left border into observed rm15 r0 must NOT treat rm15 as dead_row since rm15 r0 c=7 drop-jumps to r1[4..3].
    fog15 = SimpleFogMap()
    fog15.observe(st15_c7)
    st13_edge = _state(room=13, col=-1, row=0, have_sword=1, grid=[".P___tWWWW", "WW..bGPT+P", "WWWWWWWWWW"], links={"left": 15, "right": 7, "up": 8}, left_edge_col="..W")
    self.assertIn("GO_LEFT", available_goals(st13_edge, fog15))

    # Re-entering a non-action corridor room (rec_rm.count >= 2) deterministically follows BFS recommended_exit_dir without looping back into dead-end rm20.
    s16_a = _state(room=16, col=6, row=1, have_sword=1, grid=["WWW..P____", "T.P..PT.T.", "WWWWWWWWWW"], above_bottom_row="WWW__PssDP", links={"left": 19, "right": 15, "up": 20})
    s20_a = _state(room=20, col=5, row=2, have_sword=1, grid=["WWWWWWWWWW", "WT+...___W", "WWW__PssDP"], below_top_row="WWW..P____", links={"down": 16})
    s16_b = _state(room=16, col=4, row=0, have_sword=1, grid=["WWW..P____", "T.P..PT.T.", "WWWWWWWWWW"], above_bottom_row="WWW__PssDP", links={"left": 19, "right": 15, "up": 20})
    s19_done = _state(room=19, col=9, row=1, level=3)
    br = mock.MagicMock()
    br.get_state.side_effect = [s16_a, s20_a, s16_b, s19_done]
    br.send_skill.side_effect = [
        {"status": "reached", "reason": "reached"},
        {"status": "ok", "reason": "climbed"},
        {"status": "ok", "reason": "dropped"},
        {"status": "ok", "reason": "crossed_left", "room_changed": True},
    ]
    cl = mock.MagicMock()
    cl.decisions.create.return_value = SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_UP", confidence=0.9, probabilities={})})
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(br, client=cl, max_steps=10)
    self.assertTrue(summary["cleared"])
    self.assertEqual(cl.decisions.create.call_count, 1)  # 2nd visit to rm16 follows BFS GO_LEFT deterministically without API call!

  def test_potion_goals_and_poison_avoidance(self) -> None:
    # 1. 'H' (big red life jar) produces DRINK_POTION even when hitp_curr == hitp_max.
    st_big = _state(room=20, col=4, row=1, hitp_curr=4, hitp_max=4, grid=["WWWWWWWWWW", "WTH...___W", "WWW__PssDP"], links={"right": 12})
    self.assertEqual(available_goals(st_big), {"DRINK_POTION": "Drink potion r=1 c=2"})
    self.assertEqual(next_step(st_big, "DRINK_POTION"), ("drink_potion", {"col": 2}))

    # 2. '+' (small red heal potion) is offered only when injured (hitp_curr < hitp_max); skipped at full HP.
    st_hurt = _state(room=6, col=5, row=2, hitp_curr=2, hitp_max=4, grid=["WWWWWWWWWW", "..........", ".......+.W"], links={"left": 1})
    self.assertEqual(available_goals(st_hurt), {"DRINK_POTION": "Drink potion r=2 c=7"})
    self.assertEqual(next_step(st_hurt, "DRINK_POTION"), ("drink_potion", {"col": 7}))
    st_hurt_adj = _state(room=6, col=6, row=2, hitp_curr=2, hitp_max=4, grid=["WWWWWWWWWW", "..........", ".......+.W"], links={"left": 1})
    self.assertEqual(available_goals(st_hurt_adj), {"DRINK_POTION": "Drink potion r=2 c=7"})
    st_full = _state(room=6, col=4, row=2, hitp_curr=4, hitp_max=4, grid=["WWWWWWWWWW", "..........", ".......+.W"], links={"left": 1})
    self.assertEqual(available_goals(st_full), {"GO_LEFT": "Exit left to rm1"})
    self.assertNotIn("DRINK_POTION", available_goals(st_full))

    # 3. '-' (blue poison potion) and '~' are never offered as DRINK_POTION and remain walkable.
    st_poison = _state(room=13, col=8, row=1, hitp_curr=2, hitp_max=4, grid=[".P___tWWWW", "WW..-OP..P", "WWWWWWWWWW"], links={"left": 15, "right": 7})
    goals_p = available_goals(st_poison)
    self.assertNotIn("DRINK_POTION", goals_p)
    self.assertIn("GO_LEFT", goals_p)
    self.assertEqual(next_step(st_poison, "GO_LEFT"), ("walk_to", {"col": 2}))
    st_tilde = _state(room=13, col=6, row=1, hitp_curr=2, hitp_max=4, grid=["WWWWWWWWWW", "...~......", "WWWWWWWWWW"], links={"left": 15, "right": 7})
    self.assertNotIn("DRINK_POTION", available_goals(st_tilde))
    self.assertEqual(next_step(st_tilde, "GO_LEFT"), ("walk_to", {"col": -1}))

    # 4. Unreachable 'H' behind spikes/ceiling overhang (rm20 r2 c=5 below r1 c=5 with spikes at r2 c=6) must NOT trigger fake climb_ledge.
    st_rm20 = _state(room=20, col=5, row=2, hitp_curr=4, hitp_max=4, grid=["WWWWWWWWWW", "WTH...___W", "WWW__PssDP"], links={"down": 16})
    self.assertEqual(available_goals(st_rm20), {"GO_DOWN": "Exit down to rm16"})

    # 5. Small '+' potion 2 rows below (Level 2 rm18 r0 -> r2 basement trap) must NOT hijack GO_LEFT even when hurt or at full HP.
    st_rm18_trap = _state(room=18, col=0, row=0, hitp_curr=2, hitp_max=3, grid=["P.bT_T.BPO", "WWWP_WWWWW", "P..PDP+.WW"], links={"left": 7, "right": 11}, left_edge_col="OWP")
    goals_rm18 = available_goals(st_rm18_trap)
    self.assertNotIn("DRINK_POTION", goals_rm18)
    self.assertIn("GO_LEFT", goals_rm18)

    # 6. Standing on spikes ('s' at rm7 r2 c=7) must NOT generate a futile climb_ledge up to r1.
    st_rm7_spikes = _state(room=7, col=7, row=2, have_sword=1, grid=["W_____...G", "P.T.T.P__W", "WWWWWWWs.P"], links={"left": 13, "right": 18}, guard={"room": 7, "row": 1, "col": 0, "x": 86, "hp": 3, "alive": True})
    self.assertNotIn("FIGHT_GUARD", available_goals(st_rm7_spikes))

  def test_stamp_hud_and_recorder_set_hud(self) -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
      png_path = Path(td) / "frame_0000.png"
      Image.new("RGB", (480, 270), (20, 24, 30)).save(png_path, format="PNG")
      before_bytes = png_path.read_bytes()

      # Empty HUD string must be a strict no-op.
      _stamp_hud(png_path, "")
      self.assertEqual(png_path.read_bytes(), before_bytes)

      # Non-empty HUD string modifies top-left pill area while leaving bottom-right untouched.
      _stamp_hud(png_path, "FIGHT GUARD")
      with Image.open(png_path) as img:
        self.assertEqual(img.size, (480, 270))
        self.assertNotEqual(img.getpixel((20, 20)), (20, 24, 30))
        self.assertEqual(img.getpixel((470, 260)), (20, 24, 30))

      # BackgroundFrameRecorder.set_hud threads through capture_loop cleanly.
      fake_client = mock.MagicMock()

      def _write_frame(out_p: str | Path) -> Path:
        Image.new("RGB", (480, 270), (20, 24, 30)).save(out_p, format="PNG")
        return Path(out_p)

      fake_client.capture_frame.side_effect = _write_frame
      rec = BackgroundFrameRecorder("http://unused", Path(td) / "frames", interval_s=0.02, client=fake_client)
      rec.set_hud("PRESS BUTTON")
      with rec:
        import time as _t
        deadline = _t.monotonic() + 1.0
        while rec.frames_saved < 1 and _t.monotonic() < deadline:
          _t.sleep(0.01)
      self.assertGreaterEqual(rec.frames_saved, 1)
      with Image.open(Path(td) / "frames" / "frame_0000.png") as captured:
        self.assertNotEqual(captured.getpixel((20, 20)), (20, 24, 30))

  def test_run_episode_updates_recorder_hud(self) -> None:
    s1 = _state(room=1, col=2, row=1, level=2, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 2})
    s2 = _state(room=2, col=8, row=1, level=3)
    br = mock.MagicMock()
    br.base_url = "http://unused"
    br.get_state.side_effect = [s1, s2]
    br.send_skill.return_value = {"status": "ok", "reason": "crossed_left", "room_changed": True}
    cl = mock.MagicMock()
    with tempfile.TemporaryDirectory() as td, \
        mock.patch("pop_agent.simple_agent.BackgroundFrameRecorder") as rec_cls, \
        mock.patch("pop_agent.simple_agent.finalize_video") as fin_mock, \
        mock.patch("pop_agent.simple_agent.time.sleep"):
      rec_inst = rec_cls.return_value.__enter__.return_value
      rec_inst.frames_saved = 5
      out_webm = Path(td) / "out.webm"
      summary = run_episode(br, client=cl, max_steps=5, video_out=out_webm)
      self.assertTrue(summary["cleared"])
      rec_inst.set_hud.assert_any_call("GO LEFT")
      fin_mock.assert_called_once()
      self.assertTrue(fin_mock.call_args.kwargs["cleared"])

  def test_use_quicksave_room_entry_prefight_and_quickload(self) -> None:
    s_rm1 = _state(room=1, col=2, row=1, level=2, have_sword=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 2})
    s_rm2_guard = _state(
        room=2,
        col=7,
        row=1,
        level=2,
        have_sword=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        guard={"room": 2, "col": 5, "row": 1, "x": 140, "y": 118, "alive": True, "hp": 3},
    )
    s_dead1 = _state(room=1, col=2, row=1, level=2, have_sword=1, alive=False)
    s_dead2 = _state(room=2, col=6, row=1, level=2, have_sword=1, alive=False)
    s_clear = _state(room=2, col=6, row=1, level=3, have_sword=1)

    # 1. Default use_quicksave=False uses restart_level on death and never sends F6/F9.
    br_no_qs = mock.MagicMock()
    br_no_qs.get_state.side_effect = [s_rm1, s_dead1, s_clear]
    br_no_qs.send_skill.return_value = {"status": "failed", "reason": "kid_died", "room_changed": False}
    cl = mock.MagicMock()
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary_no = run_episode(br_no_qs, client=cl, max_steps=5)
    self.assertTrue(summary_no["cleared"])
    self.assertEqual(summary_no["deaths"], 1)
    br_no_qs.send_macro.assert_any_call("restart_level")
    qs_keys_no = [ev["key"] for c in br_no_qs.send_events.call_args_list for ev in c.args[0] if "key" in ev]
    self.assertNotIn("F6", qs_keys_no)
    self.assertNotIn("F9", qs_keys_no)

    # 2. use_quicksave=True skips redundant F6 on initial start room, saves pre-fight F6,
    #    quickloads (F9) up to 10 deaths, and falls back to restart_level if quickloaded room has 0 goals.
    s_softlock = _state(
        room=2,
        col=3,
        row=2,
        level=2,
        have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "WWW....WWW"],
        left_edge_col="WWW",
        right_edge_col="WWW",
        links={"left": 0, "right": 0, "up": 0, "down": 0},
    )
    br_qs = mock.MagicMock()
    br_qs.get_state.side_effect = [s_rm2_guard, s_dead2, s_rm2_guard, s_dead2, s_rm2_guard, s_dead2, s_softlock, s_clear]
    br_qs.send_skill.return_value = {"status": "failed", "reason": "kid_died", "room_changed": False}
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary_qs = run_episode(br_qs, client=cl, max_steps=10, use_quicksave=True)
    self.assertTrue(summary_qs["cleared"])
    self.assertEqual(summary_qs["deaths"], 3)
    qs_keys = [ev["key"] for c in br_qs.send_events.call_args_list for ev in c.args[0] if "key" in ev and ev.get("down")]
    self.assertEqual(qs_keys, ["F6", "F9", "F9", "F9"])
    br_qs.send_macro.assert_called_once_with("restart_level")

  def test_trapped_zero_goal_room_triggers_quickload_or_restart_and_records_death(self) -> None:
    s_rm9 = _state(
        room=9,
        col=8,
        row=2,
        level=3,
        have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", ".........."],
        links={"right": 1},
    )
    s_rm1 = _state(
        room=1,
        col=2,
        row=2,
        level=3,
        have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "..._......"],
        below_top_row="..........",
        links={"down": 8},
    )
    s_trapped = _state(
        room=8,
        col=3,
        row=2,
        level=3,
        have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "WWW....WWW"],
        left_edge_col="WWW",
        right_edge_col="WWW",
        links={"left": 0, "right": 0, "up": 0, "down": 0},
    )
    s_clear = _state(room=1, col=8, row=2, level=4, have_sword=1)

    # 1. With use_quicksave=True and F6 saved upon entering non-start room 1, landing in a 0-goal room triggers F9 quickload.
    br_qs = mock.MagicMock()
    br_qs.get_state.side_effect = [s_rm9, s_rm1, s_rm1, s_trapped, s_trapped, s_trapped, s_clear]
    br_qs.send_skill.return_value = {"status": "ok", "reason": "dropped", "room_changed": True}
    cl = mock.MagicMock()
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary_qs = run_episode(br_qs, client=cl, max_steps=7, use_quicksave=True)
    self.assertTrue(summary_qs["cleared"])
    self.assertEqual(summary_qs["deaths"], 1)
    qs_keys = [ev["key"] for c in br_qs.send_events.call_args_list for ev in c.args[0] if "key" in ev and ev.get("down")]
    self.assertEqual(qs_keys, ["F6", "F9"])
    br_qs.send_macro.assert_not_called()

    # 2. Without quicksave, starting/landing in a 0-goal room triggers restart_level instead of deaths == 0 break.
    br_no_qs = mock.MagicMock()
    br_no_qs.get_state.side_effect = [s_trapped, s_trapped, s_clear]
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary_no = run_episode(br_no_qs, client=cl, max_steps=4, use_quicksave=False)
    self.assertTrue(summary_no["cleared"])
    self.assertEqual(summary_no["deaths"], 1)
    br_no_qs.send_macro.assert_called_once_with("restart_level")

  def test_fatal_pits_only_recorded_for_row2_safe_hang_drop_and_chomper_walkable(self) -> None:
    cl = mock.MagicMock()
    # Intra-room r == 0 safe_hang_drop death must NOT be added to fatal_pits.
    s_r0 = _state(
        room=8,
        col=2,
        row=0,
        level=1,
        grid=["..._......", "....WWWWWW", "WWWWWWWWWW"],
    )
    s_dead_r0 = _state(room=8, col=3, row=1, level=1, alive=False)
    s_clear_l1 = _state(room=8, col=3, row=1, level=2)
    with tempfile.TemporaryDirectory() as td:
      mem_r0 = Path(td) / "mem_r0.json"
      br_r0 = mock.MagicMock()
      br_r0.get_state.side_effect = [s_r0, s_dead_r0, s_clear_l1]
      br_r0.send_skill.return_value = {"status": "ok", "reason": "dropped", "room_changed": False}
      with mock.patch("pop_agent.simple_agent.time.sleep"):
        summary_r0 = run_episode(br_r0, client=cl, max_steps=4, memory_path=mem_r0)
      self.assertEqual(summary_r0["deaths"], 1)
      self.assertEqual(SimpleFogMap.load(mem_r0).fatal_pits, set())

      # Downward r == 2 safe_hang_drop death MUST still be added to fatal_pits.
      s_r2 = _state(
          room=12,
          col=2,
          row=2,
          level=3,
          grid=["WWWWWWWWWW", "WWWWWWWWWW", "..._......"],
          below_top_row="..........",
          links={"down": 13},
      )
      s_dead_r2 = _state(room=13, col=3, row=2, level=3, alive=False)
      s_clear_l3 = _state(room=12, col=2, row=2, level=4)
      mem_r2 = Path(td) / "mem_r2.json"
      br_r2 = mock.MagicMock()
      br_r2.get_state.side_effect = [s_r2, s_dead_r2, s_dead_r2, s_clear_l3]
      br_r2.send_skill.return_value = {"status": "ok", "reason": "dropped", "room_changed": True}
      with mock.patch("pop_agent.simple_agent.time.sleep"):
        summary_r2 = run_episode(br_r2, client=cl, max_steps=4, memory_path=mem_r2)
      self.assertEqual(summary_r2["deaths"], 1)
      self.assertEqual(SimpleFogMap.load(mem_r2).fatal_pits, {(12, 2, "safe_hang_drop_R")})

    # Chomper ('c') is walkable/ledge-usable in _LEDGE (can cross chomper tile to reach right exit).
    s_chomper = _state(
        room=4,
        col=2,
        row=1,
        level=3,
        grid=["WWWWWWWWWW", "....c.....", "WWWWWWWWWW"],
        links={"right": 5},
    )
    self.assertIn("GO_RIGHT", available_goals(s_chomper))

  def test_ping_pong_disconnected_row_bounce_breaks_and_blocks_cycle_exit(self) -> None:
    # 1. With (room, row) BFS, rm11 (row 2 alcove) -> rm12 immediately masks GO_UP back to rm11
    #    on the very first visit to rm12, exiting to rm13 in 2 steps with 0 API calls.
    s_12 = _state(
        room=12,
        col=1,
        row=0,
        level=3,
        have_sword=1,
        grid=["WP__PT.P__", "WP__WWWP__", "PPDDWWWWDD"],
        left_edge_col="WWP",
        right_edge_col="WWP",
        above_bottom_row="WP__WWWP__",
        links={"left": 0, "right": 13, "up": 11, "down": 0},
    )
    s_11 = _state(
        room=11,
        col=1,
        row=2,
        level=3,
        have_sword=1,
        grid=[".TT..TT.__", "WWWWWWWP__", "WP__WWWP__"],
        left_edge_col=".WW",
        right_edge_col=".WW",
        below_top_row="WP__PT.P__",
        links={"left": 10, "right": 14, "up": 0, "down": 12},
    )
    s_13_clear = _state(room=13, col=0, row=2, level=4, have_sword=1)

    br_bfs = mock.MagicMock()
    br_bfs.get_state.side_effect = [s_11, s_12, s_12, s_13_clear, s_13_clear]
    br_bfs.send_skill.side_effect = [
        {"status": "ok", "reason": "dropped", "room_changed": True},
        {"status": "ok", "reason": "jumped", "room_changed": True},
    ]
    cl_bfs = mock.MagicMock()
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      sum_bfs = run_episode(br_bfs, client=cl_bfs, max_steps=6)
    self.assertTrue(sum_bfs["cleared"])
    self.assertEqual(sum_bfs["motor_steps"], 2)
    self.assertEqual(cl_bfs.decisions.create.call_count, 0)

    # 2. Horizontal same-row wall-split fallback: rm22 has a mid-room wall 'W' at c=4 separating
    #    c=0..3 from c=5..9 -> rm23 (?UNVISITED), so BFS sees rm22->right->23 and recommends RIGHT
    #    from rm21. Once 22 -> 21 -> 22 -> 21 occurs, pp_t + blocked_exits breaks the cycle and exits rm20.
    s_a = _state(
        room=21, col=2, row=1, level=3, have_sword=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 20, "right": 22},
    )
    s_b = _state(
        room=22, col=1, row=1, level=3, have_sword=1,
        grid=["WWWWWWWWWW", "....W.....", "WWWWWWWWWW"],
        links={"left": 21, "right": 23},
    )
    s_20_clear = _state(room=20, col=9, row=1, level=4, have_sword=1)
    br_pp = mock.MagicMock()
    br_pp.get_state.side_effect = [
        s_a,
        s_b, s_b,
        s_a, s_a,
        s_b, s_b,
        s_a, s_a,
        s_20_clear, s_20_clear,
    ]
    br_pp.send_skill.side_effect = [
        {"status": "ok", "reason": "right", "room_changed": True},
        {"status": "ok", "reason": "left", "room_changed": True},
        {"status": "ok", "reason": "right", "room_changed": True},
        {"status": "ok", "reason": "left", "room_changed": True},
        {"status": "ok", "reason": "left", "room_changed": True},
    ]
    cl_pp = mock.MagicMock()
    cl_pp.decisions.create.return_value = SimpleNamespace(
        answers={"goal": SimpleNamespace(choice="GO_RIGHT", confidence=0.9, probabilities={})}
    )
    with tempfile.TemporaryDirectory() as td, mock.patch("pop_agent.simple_agent.time.sleep"):
      map_out = Path(td) / "map.json"
      sum_pp = run_episode(br_pp, client=cl_pp, max_steps=10, map_out=map_out)
      saved_dict = json.loads(map_out.read_text(encoding="utf-8"))
    self.assertTrue(sum_pp["cleared"])
    self.assertEqual(sum_pp["motor_steps"], 5)
    self.assertIn([21, 1, "right"], saved_dict["blocked_exits"])

  def test_room_row_bfs_skips_disconnected_floor_pocket(self) -> None:
    fog = SimpleFogMap()
    # Room 11 (row=2) can go down to Room 12 (row=0 isolated solid pocket) or left to unvisited Room 10.
    # Room 12 has an unvisited right exit on row=2, but row=0 has solid floor above row=1 walls so
    # (12, 0) cannot reach (12, 2). recommended_exit_dir from (11, 2) must NOT recommend DOWN!
    s11 = _state(
        room=11,
        col=1,
        row=2,
        have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "._........"],
        left_edge_col="WW.",
        right_edge_col="WWW",
        below_top_row="WPWWWWWWWW",
        links={"left": 10, "right": 0, "up": 0, "down": 12},
    )
    s12 = _state(
        room=12,
        col=1,
        row=0,
        have_sword=1,
        grid=["WPWWWWWWWW", "WWWWWWWWWW", ".........."],
        left_edge_col="WWW",
        right_edge_col="WW.",
        above_bottom_row="._........",
        links={"left": 0, "right": 13, "up": 11, "down": 0},
    )
    fog.observe(s11)
    fog.observe(s12)
    self.assertEqual(fog.bfs_paths(11, False, start_row=2), {11: [], 12: [("down", 12)]})
    self.assertEqual(fog.recommended_exit_dir(s11), "LEFT")
    # Even if Room 11 has no left exit, (12, 2) is NOT reachable from (11, 2) so it returns "".
    s11_no_left = _state(
        room=11,
        col=1,
        row=2,
        have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "._........"],
        left_edge_col="WWW",
        right_edge_col="WWW",
        below_top_row="WPWWWWWWWW",
        links={"left": 0, "right": 0, "up": 0, "down": 12},
    )
    fog.observe(s11_no_left)
    self.assertEqual(fog.recommended_exit_dir(s11_no_left), "")

  def test_flee_guard_inner_loop_breaks_when_flee_resolved_same_room(self) -> None:
    # Turn 1: GO_DOWN sets cg={"FLEE_GUARD": ...}; Turn 2: FLEE_GUARD drops from row 1 to row 2
    # inside the same room so step_i=1 must recompute cg rather than reusing stale cg.
    s_walk = _state(room=1, col=0, row=1, level=1, grid=["WWWWWWWWWW", "...__W....", "WWW.._...."], links={"down": 2})
    s_flee = _state(
        room=1, col=2, row=1, level=1,
        grid=["WWWWWWWWWW", "...__W....", "WWW.._...."],
        links={"down": 2},
        guard={"room": 1, "col": 0, "row": 1, "x": 60, "y": 118, "alive": True, "hp": 3},
    )
    s_escaped = _state(
        room=1, col=3, row=2, level=1,
        grid=["WWWWWWWWWW", "...__W....", "WWW.._...."],
        links={"down": 2},
        guard={"room": 1, "col": 0, "row": 1, "x": 60, "y": 118, "alive": True, "hp": 3},
    )
    s_clear = _state(room=2, col=5, row=0, level=2)
    br = mock.MagicMock()
    br.get_state.side_effect = [s_walk, s_flee, s_escaped, s_clear, s_clear]
    br.send_skill.side_effect = [
        {"status": "reached", "reason": "reached", "room_changed": False},
        {"status": "ok", "reason": "dropped", "room_changed": True},
    ]
    cl = mock.MagicMock()
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(br, client=cl, max_steps=6)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["motor_steps"], 3)

  def test_zero_hp_ghost_guard_ignored(self) -> None:
    fog = SimpleFogMap()
    st_ghost = _state(
        room=1, col=3, row=1, level=1,
        grid=["WWWWWWWWWW", "TT.P_WWWWW", "WWWWWWWWWW"],
        links={"down": 2},
        guard={"room": 1, "col": 0, "row": 1, "x": 120, "hp": 0, "alive": True},
    )
    fog.observe(st_ghost)
    self.assertEqual(fog.guard_rooms, [])
    self.assertNotIn("FLEE_GUARD", available_goals(st_ghost, fog))

  def test_n_room_cycle_breaks_via_directed_edge_visits(self) -> None:
    # 3-room loop: 3 -> 4 -> 2 -> 4 -> 3 -> 4 -> 2 -> 4 -> 3 -> 4 -> 2 -> 4 -> 5 (unexplored down).
    s_3 = _state(
        room=3, col=8, row=1, level=3, have_sword=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 0, "right": 4},
    )
    s_4 = _state(
        room=4, col=4, row=1, level=3, have_sword=1,
        grid=["WWWWWWWWWW", "......_...", "WWWWWW._WW"],
        below_top_row="..........",
        links={"left": 3, "right": 2, "down": 5},
    )
    s_2 = _state(
        room=2, col=1, row=1, level=3, have_sword=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 4, "right": 0},
    )
    s_5 = _state(
        room=5, col=6, row=0, level=3, have_sword=1,
        grid=["......E...", "WWWWWWWWWW", "WWWWWWWWWW"],
        gates=[{"row": 0, "col": 6, "type": "exit_door", "is_open": True}],
    )
    s_5_clear = _state(room=5, col=6, row=0, level=4, have_sword=1)

    br = mock.MagicMock()
    # Each transition: get_state() at start of step + get_state() after settle_fall/post.
    br.get_state.side_effect = [
        s_3,
        s_4, s_4,   # 3 -> 4 (new)
        s_2, s_2,   # 4 -> 2 (new)
        s_4, s_4,   # 2 -> 4
        s_3, s_3,   # 4 -> 3 [(4,1,left)=1]
        s_4, s_4,   # 3 -> 4
        s_2, s_2,   # 4 -> 2 [(4,1,right)=1]
        s_4, s_4,   # 2 -> 4
        s_3, s_3,   # 4 -> 3 [(4,1,left)=2]
        s_4, s_4,   # 3 -> 4 (blocks (4,1,left))
        s_2, s_2,   # 4 -> 2 [(4,1,right)=2]
        s_4, s_4,   # 2 -> 4 (blocks (4,1,right), only GO_DOWN remains!)
        s_5, s_5,   # 4 -> 5 (unexplored down exit!)
        s_5_clear, s_5_clear,  # enter open exit door
    ]
    br.send_skill.return_value = {"status": "ok", "reason": "moved", "room_changed": True}
    cl = mock.MagicMock()

    def _pick_loop_goal(**kwargs: object) -> SimpleNamespace:
      criteria = kwargs["questions"]["goal"]["criteria"]  # type: ignore[index]
      for g in ("GO_LEFT", "GO_RIGHT"):
        if g in criteria:
          return SimpleNamespace(answers={"goal": SimpleNamespace(choice=g, confidence=0.9, probabilities={})})
      first = next(iter(criteria))
      return SimpleNamespace(answers={"goal": SimpleNamespace(choice=first, confidence=0.9, probabilities={})})

    cl.decisions.create.side_effect = _pick_loop_goal
    with tempfile.TemporaryDirectory() as td, mock.patch("pop_agent.simple_agent.time.sleep"):
      map_out = Path(td) / "map.json"
      summary = run_episode(br, client=cl, max_steps=20, map_out=map_out)
      saved_dict = json.loads(map_out.read_text(encoding="utf-8"))
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["motor_steps"], 13)
    self.assertIn(5, summary["visited_rooms"])
    self.assertIn([4, 1, "left"], saved_dict["blocked_exits"])
    self.assertIn([4, 1, "right"], saved_dict["blocked_exits"])
    self.assertNotIn([2, 1, "left"], saved_dict["blocked_exits"])

  def test_cul_de_sac_ping_pong_unblocks_previous_exit(self) -> None:
    # If edge_visits blocks rm13->left(12), trapping rm13 <-> rm17, ping-pong unblocks rm13->left(12).
    s_12 = _state(room=12, col=8, row=2, level=3, have_sword=1, grid=["WWWWWWWWWW", "WWWWWWWWWW", ".........."], links={"left": 0, "right": 13})
    s_13 = _state(room=13, col=4, row=2, level=3, have_sword=1, grid=["WWWWWWWWWW", "WWWWWWWWWW", ".........."], links={"left": 12, "right": 17})
    s_17 = _state(room=17, col=1, row=2, level=3, have_sword=1, grid=["WWWWWWWWWW", "WWWWWWWWWW", ".........."], links={"left": 13, "right": 0})
    s_12_clear = _state(room=12, col=8, row=2, level=4, have_sword=1)

    br = mock.MagicMock()
    # Visit 12 first so 13 -> 12 increments (13, 2, "left").
    br.get_state.side_effect = [
        s_12,
        s_13, s_13,  # 12 -> 13 (new)
        s_17, s_17,  # 13 -> 17 (new)
        s_13, s_13,  # 17 -> 13
        s_12, s_12,  # 13 -> 12 [(13,2,left)=1]
        s_13, s_13,  # 12 -> 13
        s_17, s_17,  # 13 -> 17
        s_13, s_13,  # 17 -> 13
        s_12, s_12,  # 13 -> 12 [(13,2,left)=2]
        s_13, s_13,  # 12 -> 13 (blocks (13,2,left), goes right to 17)
        s_17, s_17,  # 13 -> 17
        s_13, s_13,  # 17 -> 13 (trapped 13 <-> 17; ping-pong unblocks (13,2,left) and exits to 12!)
        s_12_clear, s_12_clear,
    ]
    br.send_skill.return_value = {"status": "ok", "reason": "moved", "room_changed": True}
    cl = mock.MagicMock()

    def _pick_goal(**kwargs: object) -> SimpleNamespace:
      criteria = kwargs["questions"]["goal"]["criteria"]  # type: ignore[index]
      for g in ("GO_LEFT", "GO_RIGHT"):
        if g in criteria:
          return SimpleNamespace(answers={"goal": SimpleNamespace(choice=g, confidence=0.9, probabilities={})})
      return SimpleNamespace(answers={"goal": SimpleNamespace(choice=next(iter(criteria)), confidence=0.9, probabilities={})})

    cl.decisions.create.side_effect = _pick_goal
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(br, client=cl, max_steps=20)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["motor_steps"], 12)

  def test_skeleton_charid4_alive_with_zero_hp_and_hazardous_loose_escape(self) -> None:
    from pop_agent.simple_agent import _guard_live

    self.assertTrue(_guard_live({"alive": True, "hp": 0, "charid": 4}))
    self.assertFalse(_guard_live({"alive": False, "hp": 0, "charid": 4}))
    self.assertFalse(_guard_live({"alive": True, "hp": 0, "charid": 2}))

    s_skel = _state(
        room=1,
        col=2,
        row=1,
        level=3,
        have_sword=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        guard={"room": 1, "col": 5, "row": 1, "x": 135, "y": 118, "alive": True, "hp": 0, "charid": 4},
    )
    self.assertIn("FIGHT_GUARD", available_goals(s_skel))

    # Standing on a collapsing 'L' over '_' immediately escapes to adjacent solid tile without an API call.
    s_loose = _state(
        room=1,
        col=8,
        row=0,
        level=3,
        have_sword=1,
        grid=["........L.", "........_.", "WWWWWWWWWW"],
        links={"left": 5},
    )
    s_clear = _state(room=1, col=7, row=0, level=4, have_sword=1)
    br = mock.MagicMock()
    br.get_state.side_effect = [s_loose, s_clear]
    br.send_skill.return_value = {"status": "reached", "reason": "reached", "room_changed": False}
    cl = mock.MagicMock()
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(br, client=cl, max_steps=3)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["api_calls"], 0)
    br.send_skill.assert_called_once_with("walk_to", col=7)

  def test_cross_border_running_jump_and_row1_down_drop_and_blind_sprint(self) -> None:
    fog = SimpleFogMap()
    fog.observe(
        _state(
            room=11,
            col=5,
            row=0,
            level=3,
            grid=["........__", "WWWWWWWW__", "WWWWWWWW__"],
            links={"left": 10},
        )
    )
    s_rm14 = _state(
        room=14,
        col=2,
        row=0,
        level=3,
        have_sword=1,
        grid=["...__.__B_", "WWWWWWWWWW", "WWWWWWWWWW"],
        left_edge_col="___",
        links={"left": 11},
    )
    sk, kw = next_step(s_rm14, "GO_LEFT", fog)
    self.assertEqual((sk, kw), ("running_jump", {"dir": "L"}))

    # Row 1 GO_DOWN through stacked empty col (r=1 '_' and r=2 '_') to room below.
    fog.observe(
        _state(
            room=3,
            col=5,
            row=1,
            level=3,
            grid=["..........", "..........", ".........."],
            links={"up": 1},
        )
    )
    s_rm1_r1 = _state(
        room=1,
        col=7,
        row=1,
        level=3,
        have_sword=1,
        grid=["WWWWWWWWWW", "........_.", "WWWWWWWW_."],
        below_top_row="........_.",
        links={"down": 3},
    )
    self.assertIn("GO_DOWN", available_goals(s_rm1_r1, fog))
    self.assertEqual(next_step(s_rm1_r1, "GO_DOWN", fog), ("safe_hang_drop", {"dir": "R"}))

  def test_quicksave_retries_up_to_10_and_skips_start_room(self) -> None:
    open_grid = ["W_________", "..........", ".........."]
    s_start = _state(room=9, col=4, row=2, level=3, have_sword=1, grid=open_grid, links={"right": 1})
    s_rm1 = _state(room=1, col=2, row=2, level=3, have_sword=1, grid=open_grid, links={"left": 9, "right": 2})
    s_dead1 = _state(room=1, col=5, row=2, level=3, alive=False, grid=open_grid, links={"left": 9, "right": 2})
    s_clear = _state(room=2, col=5, row=2, level=4, have_sword=1, grid=open_grid)
    # 5 deaths after entering rm=1 should still quickload (F9) without restart_level, and never F6 on start_rm=9.
    br = mock.MagicMock()
    br.get_state.side_effect = [
        s_start,
        s_rm1,
        s_rm1,
        s_dead1,
        s_rm1,
        s_dead1,
        s_rm1,
        s_dead1,
        s_rm1,
        s_dead1,
        s_rm1,
        s_dead1,
        s_rm1,
        s_clear,
    ]
    br.send_skill.return_value = {"status": "reached", "reason": "reached", "room_changed": False}
    cl = mock.MagicMock()
    cl.decisions.create.return_value = SimpleNamespace(
        answers={"goal": SimpleNamespace(choice="GO_RIGHT", confidence=0.9, probabilities={})}
    )
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(br, client=cl, max_steps=15, use_quicksave=True)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["deaths"], 5)
    qs_keys = [
        ev["key"]
        for c in br.send_events.call_args_list
        for ev in c.args[0]
        if "key" in ev and ev.get("down")
    ]
    self.assertEqual(qs_keys, ["F6", "F9", "F9", "F9", "F9", "F9"])
    br.send_macro.assert_not_called()

  def test_row2_safe_hang_drop_uses_hang_and_records_unsafe_drop_aborted(self) -> None:
    s_r2 = _state(
        room=11,
        col=1,
        row=2,
        level=3,
        have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "_........."],
        below_top_row="..........",
        links={"down": 12, "right": 14},
    )
    s_clear = _state(room=14, col=2, row=2, level=4, have_sword=1)
    with tempfile.TemporaryDirectory() as td:
      mem = Path(td) / "mem.json"
      br = mock.MagicMock()
      br.get_state.side_effect = [s_r2, s_r2, s_clear]
      br.send_skill.side_effect = [
          {"status": "stopped", "reason": "unsafe_drop_aborted", "room_changed": False},
          {"status": "reached", "reason": "room_changed", "room_changed": True},
      ]
      cl = mock.MagicMock()
      cl.decisions.create.side_effect = [
          SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_DOWN", confidence=0.9, probabilities={})}),
          SimpleNamespace(answers={"goal": SimpleNamespace(choice="GO_RIGHT", confidence=0.9, probabilities={})}),
      ]
      with mock.patch("pop_agent.simple_agent.time.sleep"):
        summary = run_episode(br, client=cl, max_steps=4, memory_path=mem)
      self.assertTrue(summary["cleared"])
      self.assertEqual(summary["deaths"], 0)
      br.send_events.assert_not_called()
      self.assertEqual(br.send_skill.call_args_list[0].args, ("safe_hang_drop",))
      self.assertEqual(SimpleFogMap.load(mem).fatal_pits, {(11, 2, "safe_hang_drop_L")})

  def test_immortal_skeleton_fights_only_with_pit_behind_and_flees_walled_corridor(self) -> None:
    # 1. Skeleton with pit behind (rm=1 r=1) must force FIGHT_GUARD to push into pit.
    s_pit = _state(
        room=1,
        col=2,
        row=1,
        level=3,
        have_sword=1,
        grid=[".B_____PL.", "_P.TT..P__", "_WWWWWWP__"],
        guard={"room": 1, "col": 5, "row": 1, "x": 135, "hp": 0, "alive": True, "charid": 4},
        links={"down": 3},
    )
    self.assertEqual(list(available_goals(s_pit)), ["FIGHT_GUARD"])

    # 2. Skeleton against a solid wall/door (rm=3 r=1) with GO_LEFT escape skips FIGHT_GUARD.
    s_wall = _state(
        room=3,
        col=7,
        row=1,
        level=3,
        have_sword=1,
        grid=["_WWWWWWW__", "_PLTT..P.D", "DW_WWWWWWW"],
        right_edge_col="_.W",
        guard={"room": 3, "col": 8, "row": 1, "x": 175, "hp": 0, "alive": True, "charid": 4},
        links={"left": 6, "right": 4},
    )
    self.assertEqual(list(available_goals(s_wall)), ["GO_LEFT"])

    # 3. Guard fallen off bottom of room (row=3, hp=0, alive=True) must not be treated as live or crash.
    from pop_agent.simple_agent import _guard_live
    self.assertFalse(_guard_live({"room": 3, "col": 2, "row": 3, "x": 108, "hp": 0, "alive": True, "charid": 4}))
    s_fallen = _state(
        room=3,
        col=5,
        row=1,
        level=3,
        have_sword=1,
        grid=["_WWWWWWW__", "_P_TT..P.D", "DW_WWWWWWW"],
        guard={"room": 3, "col": 2, "row": 3, "x": 108, "hp": 0, "alive": True, "charid": 4},
        links={"left": 6, "right": 4},
    )
    self.assertNotIn("FIGHT_GUARD", available_goals(s_fallen))

  def test_cross_room_pattern_memory_graph_helpers_and_persistence(self) -> None:
    fog = SimpleFogMap()
    # rm1 -> right -> rm2 (leaf dead end) and rm1 -> left -> rm3 (leads to unvisited rm4 & has button).
    fog.observe(_state(room=1, col=5, row=1, have_sword=1, links={"left": 3, "right": 2}))
    fog.observe(_state(room=2, col=1, row=1, have_sword=1, links={"left": 1}))
    fog.observe(_state(room=3, col=8, row=1, have_sword=1, grid=["WWWWWWWWWW", ".B........", "WWWWWWWWWW"], links={"left": 4, "right": 1}))
    fog.record_transition(1, 1, "right", dst_rm=2, dst_row=1, ok=False, died=True, entry_hazard=True)
    fog.record_button_gate_link((3, 1, 1), (1, 0, 9))
    fog.record_failed_goal(2, 1, "GO_UP")
    fog.record_failed_goal(2, 1, "GO_UP")

    self.assertTrue(fog.is_known_dead_end(2, have_sword=True))
    self.assertTrue(fog.is_known_dead_end(2, have_sword=True, exclude=1))
    self.assertFalse(fog.leads_to_unvisited(2, exclude=1))
    self.assertFalse(fog.leads_to_landmark(2, have_sword=True, exclude=1))
    self.assertTrue(fog.leads_to_unvisited(3, exclude=1))
    self.assertTrue(fog.leads_to_landmark(3, have_sword=True, exclude=1))
    self.assertFalse(fog.is_known_dead_end(3, have_sword=True, exclude=1))

    with tempfile.TemporaryDirectory() as td:
      p = Path(td) / "fog.json"
      fog.save(p)
      loaded = SimpleFogMap.load(p)
      self.assertEqual(loaded.transitions[(1, 1, "right")]["deaths"], 1)
      self.assertTrue(loaded.transitions[(1, 1, "right")]["entry_hazard"])
      self.assertEqual(loaded.button_gate_links[(3, 1, 1)], [(1, 0, 9)])
      self.assertEqual(loaded.failed_goals[(2, 1, "GO_UP")], 2)

  def test_cur_has_pit_ahead_and_potion_break_and_climb_failure_break(self) -> None:
    from pop_agent.simple_agent import _cur_has_pit_ahead
    st_pit = _state(room=9, col=1, row=1, level=2, have_sword=1, grid=["WWWWWWWWWW", ".B.___....", "WWWWWWWWWW"], links={"right": 23})
    self.assertTrue(_cur_has_pit_ahead(st_pit, 1, 1, "right"))
    self.assertFalse(_cur_has_pit_ahead(st_pit, 1, 6, "right"))

    # Potion break: climbing up onto a row with an 'H' potion breaks the GO_UP commit loop immediately.
    s_bot = _state(room=1, col=4, row=1, level=2, have_sword=1, grid=["...H_.....", "..........", "WWWWWWWWWW"], above_bottom_row="..........", links={"up": 22})
    s_top = _state(room=1, col=3, row=0, level=2, have_sword=1, grid=["...H_.....", "..........", "WWWWWWWWWW"], above_bottom_row="..........", links={"up": 22})
    s_clr = _state(room=1, col=3, row=0, level=3, have_sword=1, grid=["..........", "..........", ".........."])
    br = mock.MagicMock()
    br.get_state.side_effect = [s_bot, s_top, s_clr]
    br.send_skill.side_effect = [
        {"status": "ok", "reason": "climbed", "room_changed": False},
        {"status": "ok", "reason": "drunk", "room_changed": False},
    ]
    cl = mock.MagicMock()
    cl.decisions.create.return_value = SimpleNamespace(
        answers={"goal": SimpleNamespace(choice="GO_UP", confidence=0.9, probabilities={})}
    )
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(br, client=cl, max_steps=5)
    self.assertTrue(summary["cleared"])
    self.assertEqual([c.args[0] for c in br.send_skill.call_args_list], ["climb_ledge", "drink_potion"])

    # climb_ledge failure breaks out of inner commit loop even if a timed gate flips gsig.
    s_rm22 = _state(room=22, col=1, row=2, level=2, have_sword=1, grid=["WWWWWWWWWW", "._........", "W........."], gates=[{"row": 1, "col": 5, "is_open": True, "type": "gate"}], links={"left": 11})
    s_rm22_open = _state(room=22, col=1, row=2, level=2, have_sword=1, grid=["WWWWWWWWWW", "._........", ".........."], gates=[{"row": 1, "col": 5, "is_open": False, "type": "gate"}], links={"left": 11})
    s_rm22_clr = _state(room=11, col=9, row=2, level=3, have_sword=1, grid=["..........", "..........", ".........."])
    br2 = mock.MagicMock()
    br2.get_state.side_effect = [s_rm22, s_rm22_open, s_rm22_open, s_rm22_clr]
    br2.send_skill.side_effect = [
        {"status": "failed", "reason": "max_retries", "room_changed": False},
        {"status": "reached", "reason": "room_changed", "room_changed": True},
    ]
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary2 = run_episode(br2, client=cl, max_steps=5)
    self.assertTrue(summary2["cleared"])
    self.assertEqual([c.args[0] for c in br2.send_skill.call_args_list], ["climb_ledge", "walk_to"])

  def test_dijkstra_jumps_over_close_gate_plate_and_falls_back_when_blocked(self) -> None:
    # Level 4 rm=9 layout: open gate at left edge, close-gate trap plate 'b' at c=2.
    s_rm9_c8 = _state(
        room=9,
        col=8,
        row=1,
        level=4,
        have_sword=1,
        grid=["_________t", "LTbT.T.TBO", "_tWWWWWWWW"],
        left_edge_col="tOt",
        links={"left": 6, "right": 10},
    )
    self.assertEqual(next_step(s_rm9_c8, "GO_LEFT"), ("walk_to", {"col": 3}))

    s_rm9_c3 = _state(
        room=9,
        col=3,
        row=1,
        level=4,
        have_sword=1,
        grid=["_________t", "LTbT.T.TBO", "_tWWWWWWWW"],
        left_edge_col="tOt",
        links={"left": 6, "right": 10},
    )
    # c=3 -> running_jump('L') clears c=2 ('b'), c=1 ('T'), and c=0 ('L') cleanly without stepping on 'b' or falling through 'L'.
    self.assertEqual(next_step(s_rm9_c3, "GO_LEFT"), ("running_jump", {"dir": "L"}))

    # 2-tile jump over adjacent 'b' plates still jumps cleanly instead of walking onto 'b'.
    s_two_b = _state(
        room=9,
        col=4,
        row=1,
        level=4,
        have_sword=1,
        grid=["WWWWWWWWWW", ".bb.......", "WWWWWWWWWW"],
        links={"left": 6},
    )
    self.assertEqual(next_step(s_two_b, "GO_LEFT"), ("walk_to", {"col": 3}))
    s_two_b_edge = _state(
        room=9,
        col=3,
        row=1,
        level=4,
        have_sword=1,
        grid=["WWWWWWWWWW", ".bb.......", "WWWWWWWWWW"],
        links={"left": 6},
    )
    self.assertEqual(next_step(s_two_b_edge, "GO_LEFT"), ("standing_jump", {"dir": "L"}))

    # When no jump avoids 'b' (e.g., must stand on 'b' at c=2 to safe_hang_drop through '_' at c=1), fallback walk onto 'b' works.
    s_blocked = _state(
        room=9,
        col=4,
        row=1,
        level=4,
        have_sword=1,
        grid=["WWWWWWWWWW", "W_b.......", "WBWWWWWWWW"],
        links={},
    )
    self.assertIn("PRESS_BUTTON", available_goals(s_blocked))
    self.assertEqual(next_step(s_blocked, "PRESS_BUTTON"), ("walk_to", {"col": 2}))

  def test_adaptive_temp_bumps_when_repeating_room_and_respects_flag(self) -> None:
    from pop_agent.local_student import StudentDecision

    s_loop = _state(
        room=9,
        col=4,
        row=1,
        level=4,
        have_sword=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 6, "right": 10},
    )
    s_clear = _state(room=10, col=1, row=1, level=5, have_sword=1)

    seen_temps: list[float] = []

    def _decide(state, fog, goals, **kwargs):
      seen_temps.append(float(kwargs.get("temperature", -1.0)))
      return StudentDecision(
          goal="GO_RIGHT" if "GO_RIGHT" in goals else next(iter(goals)),
          confidence=0.9,
          margin=0.8,
          probs={g: (0.9 if g == "GO_RIGHT" else 0.1) for g in goals},
          latency_ms=1.0,
      )

    student = mock.MagicMock()
    student.decide.side_effect = _decide
    br = mock.MagicMock()
    # Turn 1 (rm_t=1, 2 goals -> 0.0, blacklists GO_RIGHT), Turn 2 (1 goal -> skipped, blacklists GO_LEFT),
    # Turn 3 (rm_t=3, blk cleared -> 2 goals -> bumped to 0.85!), Turn 4 cleared.
    br.get_state.side_effect = [s_loop, s_loop, s_loop, s_loop, s_clear]
    br.send_skill.side_effect = [
        {"status": "timeout", "reason": "timeout", "room_changed": False},
        {"status": "timeout", "reason": "timeout", "room_changed": False},
        {"status": "timeout", "reason": "timeout", "room_changed": False},
        {"status": "ok", "reason": "crossed_right", "room_changed": True},
    ]
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(
          br,
          student_policy=student,
          student_margin=0.0,
          student_temperature=0.0,
          adaptive_temp=True,
          max_steps=6,
      )
    self.assertTrue(summary["cleared"])
    self.assertEqual(seen_temps, [0.0, 0.85])

    seen_temps.clear()
    student.reset_mock()
    br2 = mock.MagicMock()
    br2.get_state.side_effect = [s_loop, s_loop, s_loop, s_loop, s_clear]
    br2.send_skill.side_effect = [
        {"status": "timeout", "reason": "timeout", "room_changed": False},
        {"status": "timeout", "reason": "timeout", "room_changed": False},
        {"status": "timeout", "reason": "timeout", "room_changed": False},
        {"status": "ok", "reason": "crossed_right", "room_changed": True},
    ]
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary2 = run_episode(
          br2,
          student_policy=student,
          student_margin=0.0,
          student_temperature=0.0,
          adaptive_temp=False,
          max_steps=6,
      )
    self.assertTrue(summary2["cleared"])
    self.assertEqual(seen_temps, [0.0, 0.0])

  def test_dijkstra_running_jumps_through_mirror_and_blocks_walk(self) -> None:
    # Mirror 'M' is non-walkable and cannot be standing-jumped, only running-jumped (2-3 tiles).
    s_mirror_corridor = _state(
        room=4,
        col=5,
        row=1,
        level=4,
        have_sword=1,
        grid=["WWWWWWWWWW", "....M.....", "WWWWWWWWWW"],
        links={"left": 7, "right": 11},
    )
    self.assertIn("GO_LEFT", available_goals(s_mirror_corridor))
    self.assertEqual(
        next_step(s_mirror_corridor, "GO_LEFT"),
        ("running_jump", {"dir": "L"}),
    )

    # Blocked from walking or standing-jumping when runway behind is missing.
    s_mirror_no_runway = _state(
        room=4,
        col=5,
        row=1,
        level=4,
        have_sword=1,
        grid=["WWWWWWWWWW", "....M.W...", "WWWWWWWWWW"],
        links={"left": 7},
    )
    self.assertNotIn("GO_LEFT", available_goals(s_mirror_no_runway))

    # Level 4 rm=4 geometry: running_jump left through 'M' at c=4 lands on row 1 (c=1..3) to exit left.
    s_rm4_mirror = _state(
        room=4,
        col=5,
        row=0,
        level=4,
        have_sword=1,
        grid=["____M.....", "T.T.W.PBT.", "WWWWWWWWWW"],
        links={"left": 7, "right": 11, "down": 12},
    )
    self.assertIn("GO_LEFT", available_goals(s_rm4_mirror))
    self.assertEqual(
        next_step(s_rm4_mirror, "GO_LEFT"),
        ("running_jump", {"dir": "L"}),
    )
    s_rm4_mirror_c8 = _state(
        room=4,
        col=8,
        row=0,
        level=4,
        have_sword=1,
        grid=["____M.....", "T.T.W.PBT.", "WWWWWWWWWW"],
        links={"left": 7, "right": 11, "down": 12},
    )
    self.assertEqual(
        next_step(s_rm4_mirror_c8, "GO_LEFT"),
        ("running_jump", {"dir": "L"}),
    )

    # Doortop 't' blocks walking/exiting on its right edge (wall_type=1).
    s_doortop_edge = _state(
        room=8,
        col=2,
        row=0,
        level=4,
        have_sword=1,
        grid=["...._____t", "___PT..BTO", "..BP__tWWW"],
        left_edge_col="tWW",
        links={"left": 9, "right": 1, "down": 10},
    )
    self.assertNotIn("GO_LEFT", available_goals(s_doortop_edge))

    # 4-empty-tile abyss ('____', e.g. Level 4 rm=17) is not jumpable via running_jump.
    s_rm17_4pit = _state(
        room=17,
        col=9,
        row=0,
        level=4,
        have_sword=1,
        grid=["WBP____P.O", "WWW____WWW", "WWW____WWW"],
        links={"right": 18, "up": 16, "down": 19},
    )
    self.assertNotIn("PRESS_BUTTON", available_goals(s_rm17_4pit))

    # GO_DOWN prefers drop hole leading to an unpressed 'B' in below_top_row, then avoids that dead pocket after pressing.
    fog_b17 = SimpleFogMap()
    s_rm16 = _state(
        room=16,
        col=7,
        row=2,
        level=4,
        have_sword=1,
        grid=["_________t", ".L.T.T..LG", "W_PT.T.P_t"],
        below_top_row="WBP____P.O",
        links={"left": 23, "right": 9, "down": 17},
    )
    self.assertEqual(next_step(s_rm16, "GO_DOWN", fog_b17), ("walk_to", {"col": 2}))
    fog_b17.record_button_pressed(17, 0, 1, opened_gate=True)
    s_rm16_c2 = _state(
        room=16,
        col=2,
        row=2,
        level=4,
        have_sword=1,
        grid=["_________t", ".L.T.T..LG", "W_PT.T.P_t"],
        below_top_row="WBP____P.O",
        links={"left": 23, "right": 9, "down": 17},
    )
    self.assertEqual(next_step(s_rm16_c2, "GO_DOWN", fog_b17), ("walk_to", {"col": 7}))

    # After pressing a dead-pocket button separated by 'W', _dead_row routes up to the mirror row above and BFS targets exit_doors.
    fog_rm4 = SimpleFogMap()
    fog_rm4.observe(_state(
        room=24, col=8, row=1, level=4, have_sword=1,
        grid=["_________t", ".TEET..bTO", "W_PWWWWWWW"],
        links={"left": 6, "right": 7, "down": 15},
        gates=[{"row": 1, "col": 2, "tile_id": 16, "type": "exit_door", "is_open": False}],
    ))
    fog_rm4.observe(_state(
        room=7, col=8, row=1, level=4, have_sword=1,
        grid=["_________t", "T...TL..TO", "WWWWW.P+WW"],
        links={"left": 24, "right": 4, "down": 14},
    ))
    fog_rm4.observe(_state(
        room=4, col=7, row=1, level=4, have_sword=1,
        grid=["____M.....", "T.T.W.PBT.", "WWWWWWWWWW"],
        links={"left": 7, "right": 11, "down": 12},
    ))
    s_rm11 = _state(
        room=11, col=0, row=1, level=4, have_sword=1,
        grid=["...______W", "TcP._____W", "WWWP_____W"],
        links={"left": 4, "down": 13},
    )
    fog_rm4.observe(s_rm11)
    self.assertEqual(next_step(s_rm11, "GO_LEFT", fog_rm4), ("walk_to", {"col": -1}))
    fog_rm4.record_button_pressed(4, 1, 7, opened_gate=True)
    fog_rm4.button_pressed_after_exit = True
    self.assertEqual(next_step(s_rm11, "GO_LEFT", fog_rm4), ("walk_to", {"col": 3}))
    self.assertEqual(fog_rm4.recommended_exit_dir(s_rm11, entered_from=4), "LEFT")

  def test_uturn_mask_allows_unpressed_split_pocket_button_on_row(self) -> None:
    from pop_agent.simple_agent import _apply_uturn_mask
    fog = SimpleFogMap()
    fog.observe(_state(
        room=4, col=4, row=0, level=4, have_sword=1,
        grid=["____M.....", "T.T.W.PBT.", "WWWWWWWWWW"],
        links={"left": 7, "right": 11, "down": 12},
    ))
    s_rm11 = _state(
        room=11, col=2, row=1, level=4, have_sword=1,
        grid=["...______W", "TcP._____W", "WWWP_____W"],
        links={"left": 4, "down": 13},
    )
    fog.observe(s_rm11)
    goals = {"GO_LEFT": "Exit left to rm4", "GO_DOWN": "Exit down to rm13"}
    unmasked = _apply_uturn_mask(goals, s_rm11, fog, entered_from=4)
    self.assertIn("GO_LEFT", unmasked)
    fog.record_button_pressed(4, 1, 7, opened_gate=False)
    masked = _apply_uturn_mask(goals, s_rm11, fog, entered_from=4)
    self.assertNotIn("GO_LEFT", masked)
    self.assertIn("GO_DOWN", masked)

  def test_rm18_armed_pit_jump_unblocked_and_rm22_avoids_pit_jump_into_guard_chomper(self) -> None:
    # Bug B: Armed Kid in rm=18 with guard at col=6 across '__' pit must still reach GO_RIGHT, FIGHT_GUARD, PRESS_BUTTON.
    s_rm18 = _state(
        room=18,
        col=0,
        row=0,
        level=4,
        have_sword=1,
        grid=["DO__BTT...", "WW__WWWWWW", "WWssWWWWWW"],
        left_edge_col="OWW",
        right_edge_col=".WW",
        links={"left": 17, "right": 10, "up": 9},
        gates=[{"row": 0, "col": 1, "tile_id": 4, "type": "gate", "is_open": True}],
        guard={"room": 18, "col": 6, "row": 0, "x": 142, "hp": 3, "alive": True},
    )
    av18 = available_goals(s_rm18)
    self.assertIn("PRESS_BUTTON", av18)
    self.assertIn("FIGHT_GUARD", av18)
    self.assertEqual(next_step(s_rm18, "FIGHT_GUARD"), ("walk_to", {"col": 1}))

    # Unarmed Kid still refuses to jump across a pit within 2 tiles of a guard.
    s_rm18_unarmed = dict(s_rm18, have_sword=0)
    self.assertNotIn("PRESS_BUTTON", available_goals(s_rm18_unarmed))

    # Bug A: Armed Kid at rm=22 col=1 avoids jumping straight across '_' onto chomper+guard when drop+climb bypass exists.
    s_rm22_bypass = _state(
        room=22,
        col=1,
        row=0,
        level=4,
        have_sword=1,
        grid=[".P_.cTT...", ".PDWWWWWWW", "WWWWWWWWWW"],
        links={"left": 3, "right": 21},
        guard={"room": 22, "col": 5, "row": 0, "x": 128, "hp": 3, "alive": True},
    )
    self.assertEqual(next_step(s_rm22_bypass, "FIGHT_GUARD"), ("safe_hang_drop", {"dir": "R"}))

    # When no drop+climb bypass exists and guard stands 1 tile past pit next to chomper, FIGHT_GUARD isn't suicidally offered if GO_LEFT exists.
    s_rm22_nopath = _state(
        room=22,
        col=1,
        row=0,
        level=4,
        have_sword=1,
        grid=[".P_.cTT...", "WWWWWWWWWW", "WWWWWWWWWW"],
        links={"left": 3, "right": 21},
        guard={"room": 22, "col": 4, "row": 0, "x": 114, "hp": 3, "alive": True},
    )
    av22 = available_goals(s_rm22_nopath)
    self.assertIn("GO_LEFT", av22)
    self.assertNotIn("FIGHT_GUARD", av22)

  def test_armed_pit_jump_blocks_gd_le_1_and_dst_entry_pit_detects_col5(self) -> None:
    # Armed Kid in rm=18 refuses to jump across '__' spikes if guard is at col=4 or col=5 (gd <= 1).
    for gcol in (4, 5):
      s_close = _state(
          room=18,
          col=0,
          row=0,
          level=4,
          have_sword=1,
          grid=["DO__BTT...", "WW__WWWWWW", "WWssWWWWWW"],
          left_edge_col="OWW",
          right_edge_col=".WW",
          links={"left": 17, "right": 10},
          gates=[{"row": 0, "col": 1, "tile_id": 4, "type": "gate", "is_open": True}],
          guard={"room": 18, "col": gcol, "row": 0, "x": 58 + gcol * 14, "hp": 3, "alive": True},
      )
      av_close = available_goals(s_close)
      self.assertIn("GO_LEFT", av_close)
      self.assertNotIn("PRESS_BUTTON", av_close)
      self.assertNotIn("FIGHT_GUARD", av_close)

    # _dst_has_entry_pit detects rm=13's 4-tile chasm starting at col=5 when sprinting right from rm=12.
    fog = SimpleFogMap()
    fog.observe(
        _state(
            room=13,
            col=2,
            row=0,
            level=4,
            grid=["PT.P.____W", "WWWWW____W", "WWWWW____W"],
            links={"left": 12},
        )
    )
    s_rm12 = _state(
        room=12,
        col=6,
        row=0,
        level=4,
        grid=["P..cP_B.P.", "WWWWW.P+WW", "WWWWWWWWWW"],
        links={"right": 13},
    )
    self.assertTrue(_dst_has_entry_pit(fog, s_rm12, 0, "right"))

  def test_potion_retry_limit_and_row1_dropthrough_to_below_top_row(self) -> None:
    # After >= 2 failed DRINK_POTION attempts in (room, row), available_goals does not force DRINK_POTION alone.
    s_pot = _state(
        room=7,
        col=2,
        row=2,
        level=5,
        have_sword=1,
        hitp_curr=2,
        hitp_max=3,
        grid=["..........", "WWWWWWWWWW", ".+........"],
        links={"right": 9},
    )
    fog = SimpleFogMap()
    fog.observe(s_pot)
    self.assertEqual(set(available_goals(s_pot, fog)), {"DRINK_POTION"})
    fog.failed_goals[(7, 2, "DRINK_POTION")] = 2
    av_after = available_goals(s_pot, fog)
    self.assertIn("GO_RIGHT", av_after)
    self.assertIn("DRINK_POTION", av_after)

    # Row-1 hang over pc with non-floor grid[2][c] == '_' drops cleanly onto below_top_row[c].
    s_drop = _state(
        room=10,
        col=6,
        row=1,
        level=5,
        have_sword=1,
        grid=["WWWWWWWWWW", "WT_.._pTO.", "WWWWW__WWW"],
        below_top_row="......B...",
        links={"down": 7},
    )
    av_drop = available_goals(s_drop)
    self.assertIn("GO_DOWN", av_drop)
    self.assertEqual(next_step(s_drop, "GO_DOWN"), ("safe_hang_drop", {"dir": "L"}))

  def test_shadow_chasm_offers_go_down_only_when_shadow_present(self) -> None:
    # Authentic Shadow chasm ledge (charid=1): row-1 drop into unknown chasm is explored via GO_DOWN.
    s_shadow = _state(
        room=1,
        col=7,
        row=1,
        level=6,
        have_sword=1,
        grid=["P_t_______", "PbO____B..", "WWW____WWW"],
        below_top_row="WWW____WWW",
        links={"left": 5, "right": 18, "down": 3},
        guard={"room": 1, "col": 0, "row": 1, "alive": True, "hp": 4, "charid": 1},
    )
    av_shadow = available_goals(s_shadow)
    self.assertIn("GO_DOWN", av_shadow)
    self.assertEqual(next_step(s_shadow, "GO_DOWN"), ("safe_hang_drop", {"dir": "L"}))

    # Even when links['down'] == 0, a Shadow-guarded chasm ledge offers exploratory GO_DOWN.
    s_shadow_no_down = _state(
        room=1,
        col=7,
        row=1,
        level=6,
        have_sword=1,
        grid=["P_t_______", "PbG____...", "WWW____WWW"],
        below_top_row="",
        links={"left": 5, "right": 18, "down": 0},
        guard={"room": 1, "col": 0, "row": 1, "alive": True, "hp": 4, "charid": 1},
    )
    self.assertIn("GO_DOWN", available_goals(s_shadow_no_down))

    # Normal guard (charid=2) across an unvisited 3-story chasm does NOT unlock row-1 GO_DOWN.
    s_normal_guard = _state(
        room=1,
        col=7,
        row=1,
        level=3,
        have_sword=1,
        grid=["P_t_______", "P.G____...", "WWW____WWW"],
        below_top_row="WWW____WWW",
        links={"left": 5, "right": 18, "down": 3},
        guard={"room": 1, "col": 0, "row": 1, "alive": True, "hp": 3, "charid": 2},
    )
    self.assertNotIn("GO_DOWN", available_goals(s_normal_guard))

  def test_feather_fall_potion_and_falling_entry_and_closed_gate_right(self) -> None:
    # 1. 'F' potion triggers DRINK_POTION only when is_feather_fall == 0.
    s_ff_pot = _state(
        room=1,
        col=9,
        row=2,
        level=7,
        have_sword=1,
        grid=["..___....P", "WW___WWWWW", "W_____PTFP"],
        below_top_row="W_____tWWW",
        links={"right": 2, "down": 3},
        is_feather_fall=0,
    )
    self.assertEqual(available_goals(s_ff_pot), {"DRINK_POTION": "Drink potion r=2 c=8"})
    self.assertEqual(next_step(s_ff_pot, "DRINK_POTION"), ("drink_potion", {"col": 8}))

    # 2. When is_feather_fall > 0, multi-story GO_DOWN drop across fatal_pits / '_' is allowed.
    fog_ff = SimpleFogMap()
    fog_ff.fatal_pits.add((1, 2, "safe_hang_drop_L"))
    s_ff_active = dict(s_ff_pot, is_feather_fall=25)
    s_ff_active["kid"] = dict(s_ff_pot["kid"], col=6)
    s_ff_active["grid"] = ["..___....P", "WW___WWWWW", "W_____PT.P"]
    av_ff = available_goals(s_ff_active, fog_ff)
    self.assertNotIn("DRINK_POTION", av_ff)
    self.assertIn("GO_DOWN", av_ff)
    self.assertEqual(next_step(s_ff_active, "GO_DOWN", fog_ff), ("safe_hang_drop", {"dir": "L"}))

    # 3. Standing on closed gate 'G' blocks moving right past it.
    s_on_gate = _state(
        room=19,
        col=7,
        row=0,
        level=7,
        have_sword=1,
        grid=["PGTB.bsG.P", "WWWWWWWWWW", "PGTBb.TG.P"],
        links={"left": 12, "right": 14},
        gates=[{"row": 0, "col": 7, "tile_id": 4, "type": "gate", "is_open": False}],
    )
    self.assertNotIn("GO_RIGHT", available_goals(s_on_gate))

    # 4. _settle_falling_entry holds LEFTSHIFT and climbs with UP when starting mid-fall.
    br = mock.MagicMock()
    br.get_state.side_effect = [
        {"kid": {"alive": True, "row": 1, "col": 1, "action": 2, "fall_y": 0}},
        {"kid": {"alive": True, "row": 0, "col": 1, "action": 0, "fall_y": 0}},
    ]
    settled = simple_agent._settle_falling_entry(
        br, {"kid": {"alive": True, "row": -1, "col": 2, "action": 7, "fall_y": 0}}
    )
    self.assertEqual(settled["kid"]["action"], 0)
    self.assertEqual(settled["kid"]["row"], 0)
    sent = [ev for c in br.send_events.call_args_list for ev in c.args[0]]
    self.assertIn({"key": "LEFTSHIFT", "down": True}, sent)
    self.assertIn({"key": "UP", "down": True}, sent)

  def test_unvisited_border_jump_requires_solid_current_edge(self) -> None:
    fog = SimpleFogMap()
    # L3 rm=14: empty c=9 '_' + empty right_edge_col '_' -> must NOT jump into unvisited rm=18.
    s_l3_rm14 = _state(
        room=14,
        col=8,
        row=0,
        level=3,
        have_sword=1,
        grid=["...__.__B_", "WWW__W__W_", "WWW__W__W_"],
        right_edge_col="___",
        links={"left": 11, "right": 18, "down": 13},
    )
    self.assertNotIn("GO_RIGHT", available_goals(s_l3_rm14, fog))

    # L7 rm=22: solid c=9 'P' + empty right_edge_col '_' -> CAN jump into unvisited rm=24.
    s_l7_rm22 = _state(
        room=22,
        col=5,
        row=2,
        level=7,
        have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "P..T.T...P"],
        right_edge_col="WW_",
        links={"left": 23, "right": 24, "down": 10},
    )
    self.assertIn("GO_RIGHT", available_goals(s_l7_rm22, fog))

  def test_on_goal_selected_fires_on_forced_single_goal_and_student_turns(
      self,
  ) -> None:
    from pop_agent.local_student import StudentDecision

    s_single = _state(
        room=5,
        col=4,
        row=1,
        level=1,
        have_sword=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"right": 6},
    )
    s_multi = _state(
        room=6,
        col=4,
        row=1,
        level=1,
        have_sword=1,
        grid=["WWWWWWWWWW", "......B...", "WWWWWWWWWW"],
        links={"left": 5, "right": 7},
    )
    s_clear = _state(room=7, col=1, row=1, level=2, have_sword=1)

    events: list[tuple[Any, ...]] = []

    class _SpyBridge:
      def __init__(self) -> None:
        self._states = [s_single, s_multi, s_clear]
        self._idx = 0

      def get_state(self) -> dict[str, Any]:
        st = self._states[min(self._idx, len(self._states) - 1)]
        return dict(st)

      def send_skill(self, skill: str, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        events.append(("send_skill", skill))
        self._idx += 1
        return {"status": "ok", "reason": "room_changed", "room_changed": True}

    student = mock.MagicMock()
    student.decide.return_value = StudentDecision(
        goal="GO_RIGHT",
        confidence=0.82,
        margin=0.64,
        probs={"GO_RIGHT": 0.82, "GO_UP": 0.18},
        latency_ms=1.7,
    )

    def _on_goal_selected(
        goal: str,
        skill: str,
        probs: dict[str, float],
        confidence: float,
        latency_ms: float,
    ) -> None:
      events.append(("callback", goal, skill, probs, confidence, latency_ms))

    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(
          _SpyBridge(),
          student_policy=student,
          student_margin=0.0,
          max_steps=5,
          on_goal_selected=_on_goal_selected,
      )
    self.assertTrue(summary["cleared"])
    self.assertEqual(
        events,
        [
            ("callback", "GO_RIGHT", "walk_to", {"GO_RIGHT": 1.0}, 1.0, 0.0),
            ("send_skill", "walk_to"),
            (
                "callback",
                "GO_RIGHT",
                "walk_to",
                {"GO_RIGHT": 0.82, "GO_UP": 0.18},
                0.82,
                1.7,
            ),
            ("send_skill", "walk_to"),
        ],
    )

  def test_hard_loop_breaker_breaks_two_step_ping_pong_on_second_repeat(
      self,
  ) -> None:
    from pop_agent.local_student import StudentDecision

    # Room 20 has exits left and right, plus button at col 4.
    # Student prefers GO_LEFT at col 7 and PRESS_BUTTON at col 4, causing a
    # 2-step ping-pong unless the hard loop-breaker masks GO_LEFT on repeat #2.
    s_c7 = _state(
        room=20,
        col=7,
        row=1,
        level=4,
        have_sword=1,
        grid=["WWWWWWWWWW", ".....B....", "WWWWWWWWWW"],
        links={"left": 19, "right": 21},
    )
    s_c4 = _state(
        room=20,
        col=4,
        row=1,
        level=4,
        have_sword=1,
        grid=["WWWWWWWWWW", ".....B....", "WWWWWWWWWW"],
        links={"left": 19, "right": 21},
    )
    s_done = _state(room=21, col=0, row=1, level=5, have_sword=1)

    class _PingPongBridge:
      def __init__(self) -> None:
        self.state = dict(s_c7)
        self.actions: list[tuple[int, str, dict[str, Any]]] = []

      def get_state(self) -> dict[str, Any]:
        return dict(self.state)

      def send_skill(self, skill: str, **kwargs: Any) -> dict[str, Any]:
        col = int(self.state["kid"]["col"])
        target_col = kwargs.get("col")
        self.actions.append((col, skill, dict(kwargs)))
        if target_col == 10:
          self.state = dict(s_done)
          return {"status": "ok", "reason": "crossed_right", "room_changed": True}
        if col == 7 and target_col == -1:
          self.state = dict(s_c4)
          return {"status": "ok:moved", "reason": "moved", "room_changed": False}
        if col == 4 and target_col == 5:
          self.state = dict(s_c7)
          return {"status": "ok:moved", "reason": "moved", "room_changed": False}
        return {"status": "failed", "reason": "fell", "room_changed": False}

    seen_goals: list[str] = []

    class _StubbornStudent:
      def reset_memory(self) -> None:
        pass

      def decide(self, state, fog, goals, **kwargs) -> StudentDecision:
        del fog, kwargs
        col = int(state["kid"]["col"])
        if col == 7 and "GO_LEFT" in goals:
          g = "GO_LEFT"
        elif col == 4 and "PRESS_BUTTON" in goals:
          g = "PRESS_BUTTON"
        elif "GO_RIGHT" in goals:
          g = "GO_RIGHT"
        else:
          g = next(iter(goals))
        return StudentDecision(
            goal=g,
            confidence=0.95,
            margin=0.9,
            probs={k: (0.95 if k == g else 0.05) for k in goals},
            latency_ms=0.5,
        )

    br = _PingPongBridge()
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(
          br,
          student_policy=_StubbornStudent(),
          student_margin=0.0,
          max_steps=20,
          on_goal_selected=lambda g, *_: seen_goals.append(g),
      )

    self.assertTrue(summary["cleared"])
    # Turns 1..4: GO_LEFT, PRESS_BUTTON, GO_LEFT, PRESS_BUTTON.
    # Turn 5 (2nd repeat at c=7): GO_LEFT is masked out -> GO_RIGHT clears.
    self.assertEqual(
        seen_goals,
        ["GO_LEFT", "PRESS_BUTTON", "GO_LEFT", "PRESS_BUTTON", "GO_RIGHT"],
    )

  def test_row1_safe_hang_drop_to_row2_same_col_and_facing_gd2_guard_blocked(self) -> None:
    # Level 3 rm=11 c=7 r=1 drops directly to (2, 7) via safe_hang_drop R instead of looping via r=0.
    s_rm11 = _state(
        room=11,
        col=7,
        row=1,
        level=3,
        have_sword=1,
        grid=[".TT..TT.__", "WWWWWWWP__", "WP__WWWP__"],
        below_top_row="WP__PT.P__",
        links={"left": 10, "right": 14, "up": 0, "down": 12},
    )
    self.assertIn("GO_DOWN", available_goals(s_rm11))
    self.assertEqual(next_step(s_rm11, "GO_DOWN"), ("safe_hang_drop", {"dir": "R"}))

    # Level 4 rm=18 with live guard at col=6, x=142, dir="L" blocks lethal pit jump onto col=4.
    s_rm18_facing = _state(
        room=18,
        col=0,
        row=0,
        level=4,
        have_sword=1,
        grid=["DO__BTT...", "WW__WWWWWW", "WWssWWWWWW"],
        left_edge_col="OWW",
        right_edge_col=".WW",
        links={"left": 17, "right": 10, "up": 9},
        gates=[{"row": 0, "col": 1, "tile_id": 4, "type": "gate", "is_open": True}],
        guard={"room": 18, "col": 6, "row": 0, "x": 142, "dir": "L", "hp": 3, "alive": True},
    )
    av_facing = available_goals(s_rm18_facing)
    self.assertIn("GO_LEFT", av_facing)
    self.assertNotIn("PRESS_BUTTON", av_facing)
    self.assertNotIn("FIGHT_GUARD", av_facing)

    # Guard farther back (x=156) still permits the pit jump.
    s_rm18_far = dict(
        s_rm18_facing,
        guard={"room": 18, "col": 7, "row": 0, "x": 156, "dir": "L", "hp": 3, "alive": True},
    )
    self.assertIn("PRESS_BUTTON", available_goals(s_rm18_far))

  def test_fight_guard_crosses_chomper_first_and_sprint_respects_same_row_down_exit(self) -> None:
    # Level 4 rm=22: armed Kid at (0, 3) with chomper at (0, 4) and guard at (0, 9) crosses via walk_to(5) first.
    s_rm22 = _state(
        room=22,
        col=3,
        row=0,
        level=4,
        have_sword=1,
        grid=[".P_.cTT...", ".PDWWWWWWW", "WWWWWWWWWW"],
        links={"left": 3, "right": 21, "up": 2, "down": 0},
        guard={"room": 22, "row": 0, "col": 9, "x": 184, "dir": "L", "hp": 3, "alive": True},
    )
    self.assertEqual(next_step(s_rm22, "FIGHT_GUARD"), ("walk_to", {"col": 5}))

    # Once past the chomper at (0, 5), FIGHT_GUARD engages directly with fight_guard.
    s_rm22_past = dict(s_rm22)
    s_rm22_past["kid"] = dict(s_rm22["kid"], col=5, x=152)
    self.assertEqual(next_step(s_rm22_past, "FIGHT_GUARD"), ("fight_guard", {"max_sec": 25.0}))

    # sprint_steps after a remote button press must not override GO_DOWN on current row with GO_LEFT.
    s1 = _state(room=1, col=8, row=1, level=4, have_sword=1, grid=["_________t", "T...TEETBG", "WWWWWWWWWW"], left_edge_col="tOW", right_edge_col="_.W", links={"left": 8, "right": 2, "down": 3})
    s8_btn = _state(room=8, col=2, row=2, level=4, have_sword=1, grid=["...._____t", "___PT..BTO", "..BP__tWWW"], left_edge_col="tO.", right_edge_col="TOW", links={"left": 9, "right": 1, "down": 10})
    s10_exit = _state(room=10, col=3, row=0, level=5, have_sword=1, grid=["...P..GTT.", "WWWWWWWWWW", "WWWWWWWWWW"], links={"left": 18, "right": 3, "up": 8})
    bridge = mock.MagicMock()
    cur_state = [s1]
    def _send_skill(skill: str, **kw: Any) -> dict[str, Any]:
      if cur_state[0]["drawn_room"] == 1 and skill == "walk_to" and kw.get("col") == -1:
        cur_state[0] = s8_btn
        return {"status": "reached", "reason": "room_changed", "room_changed": True}
      if cur_state[0]["drawn_room"] == 8 and skill == "walk_to" and kw.get("col") == 3:
        cur_state[0] = _state(room=8, col=3, row=2, level=4, have_sword=1, grid=["...._____t", "___PT..BTO", "..BP__tWWW"], left_edge_col="tO.", right_edge_col="TOW", links={"left": 9, "right": 1, "down": 10})
        return {"status": "reached", "reason": "reached", "room_changed": False}
      if cur_state[0]["drawn_room"] == 8 and skill == "safe_hang_drop":
        cur_state[0] = s10_exit
        return {"status": "ok", "reason": "dropped", "room_changed": True}
      return {"status": "reached", "reason": "reached", "room_changed": False}
    bridge.get_state.side_effect = lambda: cur_state[0]
    bridge.send_skill.side_effect = _send_skill
    seen_goals: list[str] = []
    stu = mock.MagicMock()
    stu.decide.side_effect = lambda st, fog, goals, **kw: mock.MagicMock(
        goal="PRESS_BUTTON" if (st["drawn_room"] == 8 and "PRESS_BUTTON" in goals) else ("GO_DOWN" if "GO_DOWN" in goals else next(iter(goals))),
        confidence=0.9, latency_ms=1.0, margin=0.9,
        probs={g: 0.5 for g in goals},
    )
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(
          bridge, client=None, max_turns=8, use_quicksave=False,
          student_policy=stu, student_margin=0.0, student_temperature=0.0,
          on_goal_selected=lambda g, sk, pr, c, l: seen_goals.append(g),
      )
    self.assertTrue(summary["cleared"])
    self.assertIn("GO_DOWN", seen_goals)
    self.assertEqual(seen_goals[-1], "GO_DOWN")

    # Conversely, when the recommended horizontal room has a closed gate 'G' (L7 rm=14 -> rm=19),
    # sprint_steps overrides GO_DOWN on row 2 so the timed gate isn't missed.
    s19_gate = _state(room=19, col=8, row=0, level=7, have_sword=1, grid=["TT....PPPP", "WWWWWWWWWW", "P..P..PGPP"], right_edge_col="..G", links={"left": 12, "right": 14})
    s14_r0 = _state(room=14, col=0, row=0, level=7, have_sword=1, grid=[".B________", "PP________", "PPP_______"], left_edge_col="..O", links={"left": 19, "down": 21})
    s14_btn = _state(room=14, col=1, row=0, level=7, have_sword=1, grid=[".B________", "PP________", "PPP_______"], left_edge_col="..O", links={"left": 19, "down": 21})
    s14_r2 = _state(room=14, col=2, row=2, level=7, have_sword=1, grid=[".B________", "PP________", "PPP_______"], left_edge_col="..O", links={"left": 19, "down": 21})
    s19_win = _state(room=19, col=7, row=2, level=8, have_sword=1)
    br2 = mock.MagicMock()
    cur2 = [s19_gate]
    def _send_skill2(skill: str, **kw: Any) -> dict[str, Any]:
      if cur2[0]["drawn_room"] == 19 and skill == "walk_to":
        cur2[0] = s14_r0
        return {"status": "reached", "reason": "room_changed", "room_changed": True}
      if cur2[0]["drawn_room"] == 14 and cur2[0]["kid"]["row"] == 0 and skill == "walk_to":
        cur2[0] = s14_btn
        return {"status": "reached", "reason": "reached", "room_changed": False}
      if cur2[0]["drawn_room"] == 14 and cur2[0]["kid"]["row"] == 0 and skill == "safe_hang_drop":
        cur2[0] = s14_r2
        return {"status": "ok", "reason": "dropped", "room_changed": False}
      if cur2[0]["drawn_room"] == 14 and cur2[0]["kid"]["row"] == 2 and skill == "blind_sprint":
        cur2[0] = s19_win
        return {"status": "ok", "reason": "passed_gate", "room_changed": True}
      return {"status": "reached", "reason": "reached", "room_changed": False}
    br2.get_state.side_effect = lambda: cur2[0]
    br2.send_skill.side_effect = _send_skill2
    seen2: list[tuple[str, str]] = []
    stu2 = mock.MagicMock()
    stu2.decide.side_effect = lambda st, fog, goals, **kw: mock.MagicMock(
        goal="GO_RIGHT" if (st["drawn_room"] == 19 and "GO_RIGHT" in goals) else (
            "PRESS_BUTTON" if (st["drawn_room"] == 14 and st["kid"]["row"] == 0 and "PRESS_BUTTON" in goals) else (
                "GO_DOWN" if "GO_DOWN" in goals else next(iter(goals))
            )
        ),
        confidence=0.9, latency_ms=1.0, margin=0.9,
        probs={g: 0.5 for g in goals},
    )
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary2 = run_episode(
          br2, client=None, max_turns=8, use_quicksave=False,
          student_policy=stu2, student_margin=0.0, student_temperature=0.0,
          on_goal_selected=lambda g, sk, pr, c, l: seen2.append((g, sk)),
      )
    self.assertTrue(summary2["cleared"])
    self.assertEqual(seen2[-1], ("GO_LEFT", "blind_sprint"))

  def test_smart_potion_gating_and_2room_noprogress_loop_breaker(self) -> None:
    # 1. Smart potion gating: '+' skipped at full HP, offered when injured; 'H' and 'F' offered appropriately.
    s_full_plus = _state(room=3, col=4, row=1, hitp_curr=3, hitp_max=3, grid=["WWWWWWWWWW", ".....+....", "WWWWWWWWWW"], links={"left": 2, "right": 4})
    self.assertNotIn("DRINK_POTION", available_goals(s_full_plus))
    s_hurt_plus = dict(s_full_plus, hitp_curr=2)
    self.assertEqual(available_goals(s_hurt_plus), {"DRINK_POTION": "Drink potion r=1 c=5"})
    s_full_h = _state(room=3, col=4, row=1, hitp_curr=3, hitp_max=3, grid=["WWWWWWWWWW", ".....H....", "WWWWWWWWWW"], links={"left": 2, "right": 4})
    self.assertEqual(available_goals(s_full_h), {"DRINK_POTION": "Drink potion r=1 c=5"})
    s_full_f = _state(room=3, col=4, row=1, hitp_curr=3, hitp_max=3, is_feather_fall=0, grid=["WWWWWWWWWW", ".....F....", "WWWWWWWWWW"], links={"left": 2, "right": 4})
    self.assertEqual(available_goals(s_full_f), {"DRINK_POTION": "Drink potion r=1 c=5"})
    self.assertNotIn("DRINK_POTION", available_goals(dict(s_full_f, is_feather_fall=10)))

    # 2. 2-room no-progress loop-breaker: rm10 -> rm11 -> rm10 (with no button/gate/sword/guard change)
    #    masks GO_RIGHT (back to rm11) when len(goals) >= 2, forcing GO_LEFT to exit rm12.
    s10 = _state(room=10, col=5, row=1, level=3, have_sword=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 12, "right": 11})
    s11 = _state(room=11, col=2, row=1, level=3, have_sword=1, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 10, "right": 0})
    s12_win = _state(room=12, col=8, row=1, level=4, have_sword=1)
    br = mock.MagicMock()
    br.get_state.side_effect = [s10, s11, s11, s10, s10, s12_win, s12_win]
    br.send_skill.return_value = {"status": "ok", "reason": "moved", "room_changed": True}
    seen_cands: list[list[str]] = []
    stu = mock.MagicMock()

    def _stu_decide(st: Any, fog: Any, goals: dict[str, str], **kw: Any) -> Any:
      seen_cands.append(sorted(goals))
      g = "GO_RIGHT" if "GO_RIGHT" in goals else next(iter(goals))
      return mock.MagicMock(goal=g, confidence=0.9, latency_ms=1.0, margin=0.9, probs={k: 0.5 for k in goals})

    stu.decide.side_effect = _stu_decide
    traj: list[dict[str, Any]] = []
    from headless.ppo_rollout import ppo_reward
    with mock.patch("pop_agent.simple_agent.time.sleep"):
      summary = run_episode(
          br, client=None, max_turns=6, use_quicksave=False,
          student_policy=stu, student_margin=0.0, student_temperature=0.0,
          rl_trajectory_out=traj, reward_fn=ppo_reward,
      )
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["motor_steps"], 3)
    # After 10 -> 11 -> 10, GO_RIGHT (back to rm11) is masked, leaving only GO_LEFT (no decide call needed).
    self.assertEqual(seen_cands, [["GO_LEFT", "GO_RIGHT"]])
    # Second decision (rm11 -> rm10) is a zero-progress immediate revisit + cycle, earning -0.08 - 1.5 - 0.05 = -1.63.
    self.assertEqual(len(traj), 3)
    self.assertAlmostEqual(traj[1]["reward"], -1.63)
    self.assertTrue(traj[2]["cleared"])

    # 3. Injured-heal reward inside run_episode: drinking '+' while injured (hp 2/3 -> 3/3) yields injured_healed=True.
    s_pot_inj = _state(room=3, col=5, row=1, level=3, hitp_curr=2, hitp_max=3, grid=["WWWWWWWWWW", ".....+....", "WWWWWWWWWW"], links={"left": 2, "right": 4})
    s_pot_healed = _state(room=3, col=5, row=1, level=3, hitp_curr=3, hitp_max=3, grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"], links={"left": 2, "right": 4})
    br_pot = mock.MagicMock()
    br_pot.get_state.side_effect = [s_pot_inj, s_pot_healed, s_pot_healed]
    br_pot.send_skill.return_value = {"status": "ok:drunk", "reason": "drunk", "room_changed": False}
    seen_pot_kwargs: list[dict[str, Any]] = []

    def _cap_reward(**kw: Any) -> float:
      seen_pot_kwargs.append(dict(kw))
      return float(ppo_reward(**kw))

    with mock.patch("pop_agent.simple_agent.time.sleep"):
      run_episode(
          br_pot, client=None, max_turns=1, use_quicksave=False,
          student_policy=stu, student_margin=0.0, student_temperature=0.0,
          rl_trajectory_out=[], reward_fn=_cap_reward,
      )
    self.assertEqual(len(seen_pot_kwargs), 1)
    self.assertTrue(seen_pot_kwargs[0]["potion_drunk"])
    self.assertTrue(seen_pot_kwargs[0]["injured_healed"])


if __name__ == "__main__":
  absltest.main()
