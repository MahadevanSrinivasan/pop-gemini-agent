"""Deterministic offline unit tests for room_navigator, room_goals_policy, and CLI wiring."""

from types import SimpleNamespace
import json
from pathlib import Path
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized

from pop_agent import cli
from pop_agent.room_goals_policy import RoomGoalsPolicy, execute_motor_step, run_room_goals_loop
from pop_agent.room_navigator import available_room_goals, next_motor_step
from pop_agent.world_map import FogOfWarMap


def _state(
    room: int = 1,
    col: int = 4,
    row: int = 2,
    level: int = 1,
    alive: bool = True,
    have_sword: int = 0,
    sword_drawn: int = 0,
    grid: list[str] | None = None,
    links: dict[str, int] | None = None,
    gates: list[dict[str, object]] | None = None,
    guard: dict[str, object] | None = None,
    left_edge_col: str = "",
    right_edge_col: str = "",
    above_bottom_row: str = "",
    below_top_row: str = "..........",
) -> dict[str, object]:
  """Builds a deterministic SDLPoP /state payload for room navigator tests."""
  default_grid = ["W_________", "..........", "W........W"]
  g = grid or default_grid
  return {
      "ok": True,
      "level": level,
      "drawn_room": room,
      "have_sword": have_sword,
      "hitp_curr": 3,
      "kid": {
          "room": room,
          "col": col,
          "row": row,
          "x": 58 + col * 14,
          "y": 181,
          "dir": "R",
          "alive": alive,
          "sword": sword_drawn,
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


class RoomNavigatorTest(parameterized.TestCase):
  """Tests for intra-room Dijkstra navigation and room-goal decisions loop."""

  @parameterized.named_parameters(
      dict(
          testcase_name="standing_jump_right_over_1_tile_spike",
          col=2,
          row_str="...s.S....",
          links={"left": 0, "right": 0, "up": 0, "down": 0},
          left_edge="",
          right_edge="",
          expected_goal="PICKUP_SWORD",
          expected_step=("standing_jump", {"dir": "R"}),
      ),
      dict(
          testcase_name="standing_jump_left_over_1_tile_border_pit",
          col=1,
          row_str="_.........",
          links={"left": 5, "right": 0, "up": 0, "down": 0},
          left_edge="...",
          right_edge="",
          expected_goal="GO_LEFT",
          expected_step=("standing_jump", {"dir": "L"}),
      ),
  )
  def test_standing_jump_over_1_tile_gap(
      self, col: int, row_str: str, links: dict[str, int], left_edge: str,
      right_edge: str, expected_goal: str, expected_step: tuple[str, dict[str, object]],
  ) -> None:
    st = _state(
        col=col, row=1, grid=["WWWWWWWWWW", row_str, "WWWWWWWWWW"],
        links=links, left_edge_col=left_edge, right_edge_col=right_edge,
    )
    goals = available_room_goals(st)
    self.assertIn(expected_goal, goals)
    self.assertEqual(next_motor_step(st, expected_goal), expected_step)

  @parameterized.named_parameters(
      dict(testcase_name="2_tile_chasm_with_runway", col=1, row_str="...__..S..", expect_sword=True),
      dict(testcase_name="3_tile_chasm_with_runway", col=1, row_str="...___..S.", expect_sword=True),
      dict(testcase_name="rejects_less_than_2_tile_runway", col=1, row_str="W.___..S..", expect_sword=False),
      dict(testcase_name="rejects_wall_landing", col=2, row_str="...__W.S..", expect_sword=False),
      dict(testcase_name="rejects_closed_gate_landing", col=2, row_str="...__G.S..", expect_sword=False),
  )
  def test_running_jump_chasm_and_runway_validation(
      self, col: int, row_str: str, expect_sword: bool
  ) -> None:
    gates = [{"row": 1, "col": 5, "type": "gate", "is_open": False}] if "G" in row_str else []
    st = _state(col=col, row=1, grid=["WWWWWWWWWW", row_str, "WWWWWWWWWW"], gates=gates)
    goals = available_room_goals(st)
    if expect_sword:
      self.assertIn("PICKUP_SWORD", goals)
      self.assertEqual(next_motor_step(st, "PICKUP_SWORD"), ("walk_to", {"col": 2}))
      st_at_edge = _state(col=2, row=1, grid=["WWWWWWWWWW", row_str, "WWWWWWWWWW"], gates=gates)
      self.assertEqual(next_motor_step(st_at_edge, "PICKUP_SWORD"), ("running_jump", {"dir": "R"}))
    else:
      self.assertNotIn("PICKUP_SWORD", goals)

  @parameterized.named_parameters(
      dict(testcase_name="left_boundary_pillar", left_edge="PWW", expect_left=True),
      dict(testcase_name="left_boundary_open_gate", left_edge="OWW", expect_left=True),
      dict(testcase_name="left_boundary_closed_gate", left_edge="GWW", expect_left=False),
  )
  def test_boundary_ledge_climb(self, left_edge: str, expect_left: bool) -> None:
    st = _state(
        col=0, row=1,
        grid=["_WWWWWWWWW", ".........W", "WWWWWWWWWW"],
        links={"left": 4, "right": 0, "up": 0, "down": 0},
        left_edge_col=left_edge,
    )
    goals = available_room_goals(st)
    if expect_left:
      self.assertIn("GO_LEFT", goals)
      self.assertEqual(next_motor_step(st, "GO_LEFT"), ("climb_ledge", {"dir": "L"}))
    else:
      self.assertNotIn("GO_LEFT", goals)

  def test_border_col_minus1_handles_both_ledge_and_room_wrap(self) -> None:
    st_ledge = _state(
        room=2, col=-1, row=0,
        grid=["__WWWW__WW", "T.PT.PD.P.", "WWWWWWWWWW"],
        links={"left": 6, "right": 3, "up": 1, "down": 0},
        left_edge_col="PWW",
    )
    st_ledge["kid"]["x"] = 56
    self.assertIn("GO_LEFT", available_room_goals(st_ledge))
    self.assertEqual(next_motor_step(st_ledge, "GO_LEFT"), ("walk_to", {"col": -1}))

    st_wrap = _state(
        room=6, col=-1, row=0,
        grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWssWWWWW"],
        links={"left": 8, "right": 2, "up": 5, "down": 0},
        left_edge_col="GWW", right_edge_col="_TW",
    )
    st_wrap["kid"]["x"] = 196
    goals_wrap = available_room_goals(st_wrap)
    self.assertIn("PRESS_BUTTON", goals_wrap)
    self.assertEqual(next_motor_step(st_wrap, "PRESS_BUTTON"), ("walk_to", {"col": 4}))

    st_wall_wrap = _state(
        room=7, col=9, row=1,
        grid=["__B.PL_PTG", "T.P.P__WWW", "WWW_P.DP.W"],
        links={"left": 20, "right": 8, "up": 17, "down": 14},
    )
    st_wall_wrap["kid"]["x"] = 74
    self.assertIn("GO_LEFT", available_room_goals(st_wall_wrap))
    self.assertEqual(next_motor_step(st_wall_wrap, "GO_LEFT"), ("walk_to", {"col": -1}))

    st_gate_wrap = _state(
        room=12, col=9, row=0,
        grid=[".LLB__.P.G", "P..W__WWWW", "WWWWs_WWWW"],
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": False}],
    )
    st_gate_wrap["kid"]["x"] = 168
    self.assertIn("PRESS_BUTTON", available_room_goals(st_gate_wrap))
    self.assertEqual(next_motor_step(st_gate_wrap, "PRESS_BUTTON"), ("walk_to", {"col": 6}))

    st_edge_drop_in = _state(
        room=20, col=9, row=0,
        grid=["_...WWWWWW", "T.._P.B.PP", "WWWW__WWWW"],
        links={"left": 12, "right": 7, "up": 0, "down": 0},
        left_edge_col="OPW",
    )
    st_edge_drop_in["kid"]["x"] = 54
    self.assertIn("PRESS_BUTTON", available_room_goals(st_edge_drop_in))
    self.assertEqual(next_motor_step(st_edge_drop_in, "PRESS_BUTTON"), ("safe_hang_drop", {"dir": "R"}))
    st_edge_closed_gate = _state(
        room=20, col=-1, row=0,
        grid=["_...WWWWWW", "T.._P.B.PP", "WWWW__WWWW"],
        links={"left": 12, "right": 7, "up": 0, "down": 0},
        left_edge_col="GWW",
    )
    self.assertEqual(available_room_goals(st_edge_closed_gate), {})

    st_edge_open_gate = _state(
        room=12, col=6, row=0,
        grid=[".LLB__.P.O", "P..W__WWWW", "WWWWs_WWWW"],
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    self.assertEqual(next_motor_step(st_edge_open_gate, "PRESS_BUTTON"), ("standing_jump", {"dir": "L"}))

    st_rm12_back = _state(
        room=12, col=3, row=0,
        grid=[".L_B__.P.O", "P..W__WWWW", "WWWWs_WWWW"],
        links={"left": 15, "right": 20, "up": 16, "down": 19},
        right_edge_col="_TW",
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    self.assertIn("GO_RIGHT", available_room_goals(st_rm12_back))
    self.assertEqual(next_motor_step(st_rm12_back, "GO_RIGHT"), ("standing_jump", {"dir": "R"}))
    st_rm12_walk_exit = _state(
        room=12, col=6, row=0,
        grid=[".L_B__.P.O", "P..W__WWWW", "WWWWs_WWWW"],
        links={"left": 15, "right": 20, "up": 16, "down": 19},
        right_edge_col="_TW",
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    self.assertIn("GO_RIGHT", available_room_goals(st_rm12_walk_exit))
    self.assertEqual(next_motor_step(st_rm12_walk_exit, "GO_RIGHT"), ("walk_to", {"col": 10}))

    st_rm6_step_drop_exit = _state(
        room=6, col=6, row=0,
        grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWssWWWWW"],
        links={"left": 8, "right": 2, "up": 5, "down": 0},
        right_edge_col="_TW",
    )
    self.assertIn("GO_RIGHT", available_room_goals(st_rm6_step_drop_exit))
    st_rm7_open_gate_sj2 = _state(
        room=7, col=4, row=0,
        grid=["__B.P__PTO", "T.P.P__WWW", "WWWLP..P.W"],
        links={"left": 20, "right": 8, "up": 17, "down": 14},
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    self.assertEqual(next_motor_step(st_rm7_open_gate_sj2, "GO_RIGHT"), ("standing_jump", {"dir": "R"}))
    st_rm6_unsafe_drop = _state(
        room=6, col=6, row=0,
        grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWssWWWWW"],
        links={"left": 8, "right": 2, "up": 5, "down": 0},
        right_edge_col="_sW",
    )
    self.assertNotIn("GO_RIGHT", available_room_goals(st_rm6_unsafe_drop))

  def test_above_bottom_row_climb_up(self) -> None:
    st = _state(
        col=2, row=0,
        grid=["....WWWWWW", "WWWWWWWWWW", "WWWWWWWWWW"],
        links={"left": 0, "right": 0, "up": 7, "down": 0},
        above_bottom_row="WW._WWWWWW",
    )
    self.assertIn("GO_UP", available_room_goals(st))
    self.assertEqual(next_motor_step(st, "GO_UP"), ("walk_to", {"col": 3}))
    st_under = _state(
        col=3, row=0,
        grid=["....WWWWWW", "WWWWWWWWWW", "WWWWWWWWWW"],
        links={"left": 0, "right": 0, "up": 7, "down": 0},
        above_bottom_row="WW._WWWWWW",
    )
    self.assertEqual(next_motor_step(st_under, "GO_UP"), ("climb_ledge", {"dir": "L"}))

    # Ceiling opening over an unwalkable pit: Kid stands on adjacent solid tile (0, 1) to climb UP.
    st_edge_up = _state(
        room=1, col=1, row=0,
        grid=["WP___P....", "WW__.PT.T.", "WWDDWWWWWW"],
        links={"left": 0, "right": 6, "up": 22, "down": 0},
        above_bottom_row="WP__WWWWWW",
    )
    self.assertIn("GO_UP", available_room_goals(st_edge_up))
    self.assertEqual(next_motor_step(st_edge_up, "GO_UP"), ("climb_ledge", {"dir": "L"}))

  def test_safe_hang_drop_vs_lethal_shaft_and_spikes(self) -> None:
    safe_st = _state(col=3, row=0, grid=[".._.WWWWWW", "W.B.WWWWWW", "WWWWWWWWWW"])
    self.assertIn("PRESS_BUTTON", available_room_goals(safe_st))
    self.assertEqual(next_motor_step(safe_st, "PRESS_BUTTON"), ("safe_hang_drop", {"dir": "L"}))

    shaft_st = _state(col=3, row=0, grid=[".._.WWWWWW", ".._.WWWWWW", "..B.WWWWWW"])
    self.assertNotIn("PRESS_BUTTON", available_room_goals(shaft_st))

    spike_st = _state(col=3, row=0, grid=[".._.WWWWWW", "..s.WWWWWW", "WWWWWWWWWW"])
    self.assertNotIn("PRESS_BUTTON", available_room_goals(spike_st))

    r2_spikes = _state(
        col=3, row=2, grid=["WWWWWWWWWW", "WWWWWWWWWW", "W._......W"],
        links={"left": 0, "right": 0, "up": 0, "down": 8}, below_top_row="WWsWWWWWWW",
    )
    self.assertNotIn("GO_DOWN", available_room_goals(r2_spikes))

    r2_safe = _state(
        col=3, row=2, grid=["WWWWWWWWWW", "WWWWWWWWWW", "W._......W"],
        links={"left": 0, "right": 0, "up": 0, "down": 8}, below_top_row="WW.WWWWWWW",
    )
    self.assertIn("GO_DOWN", available_room_goals(r2_safe))
    self.assertEqual(next_motor_step(r2_safe, "GO_DOWN"), ("safe_hang_drop", {"dir": "L"}))

  def test_loose_floor_drop_and_walk_avoidance(self) -> None:
    st_spike = _state(
        col=2, row=2,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "W..LLLLB.W"],
        links={"left": 0, "right": 0, "up": 0, "down": 9},
        below_top_row="...ssss...",
    )
    goals_spike = available_room_goals(st_spike)
    self.assertNotIn("GO_DOWN", goals_spike)
    self.assertNotIn("PRESS_BUTTON", goals_spike)

    st_drop = _state(
        col=1, row=2,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "W..LLLLB.W"],
        links={"left": 0, "right": 0, "up": 0, "down": 9},
        below_top_row="...____...",
    )
    goals_drop = available_room_goals(st_drop)
    self.assertIn("GO_DOWN", goals_drop)
    self.assertNotIn("PRESS_BUTTON", goals_drop)
    self.assertEqual(next_motor_step(st_drop, "GO_DOWN"), ("walk_to", {"col": 2}))
    st_adj = _state(
        col=2, row=2,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "W..LLLLB.W"],
        links={"left": 0, "right": 0, "up": 0, "down": 9},
        below_top_row="...____...",
    )
    self.assertEqual(next_motor_step(st_adj, "GO_DOWN"), ("walk_to", {"col": 3}))

    # Broken loose floor leaving '_' over open below_top_row allows safe_hang_drop unless fatal or known shaft.
    fow = FogOfWarMap()
    st_broken = _state(
        room=1, col=8, row=2,
        grid=["___.....WW", "TT.P_WWWWW", "WWWWDP_..W"],
        links={"left": 5, "right": 0, "up": 0, "down": 2},
        below_top_row="__WWWW__WW",
    )
    self.assertIn("GO_DOWN", available_room_goals(st_broken, fow))
    self.assertEqual(next_motor_step(st_broken, "GO_DOWN", fow), ("walk_to", {"col": 7}))
    fow.record_fatal_action(1, 2, "safe_hang_drop_L")
    fow.record_fatal_action(1, 2, "safe_hang_drop_R")
    self.assertNotIn("GO_DOWN", available_room_goals(st_broken, fow))

  def test_buttons_sword_guard_and_exit_door_targets(self) -> None:
    fow = FogOfWarMap()
    fow._noop_buttons.add((1, 2, 6))
    fow._pressed_buttons.add((1, 2, 7))
    st = _state(
        room=1, col=4, row=2, have_sword=0,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "W.S..EBb.W"],
        gates=[{"row": 2, "col": 5, "tile_id": 16, "type": "exit_door", "is_open": False}],
    )
    goals = available_room_goals(st, fow)
    self.assertNotIn("PRESS_BUTTON", goals)
    self.assertNotIn("ENTER_EXIT_DOOR", goals)
    self.assertIn("PICKUP_SWORD", goals)
    self.assertEqual(next_motor_step(st, "PICKUP_SWORD", fow), ("walk_to", {"col": 2}))

    st_on_s = _state(room=1, col=2, row=2, have_sword=0, grid=["WWWWWWWWWW", "WWWWWWWWWW", "W.S......W"])
    self.assertEqual(next_motor_step(st_on_s, "PICKUP_SWORD", fow), ("pickup", {}))

    st_gate = _state(
        room=1, col=4, row=2, have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "W..E..BbGW"],
        gates=[
            {"row": 2, "col": 3, "tile_id": 16, "type": "exit_door", "is_open": True},
            {"row": 2, "col": 8, "tile_id": 4, "type": "gate", "is_open": False},
        ],
    )
    goals_gate = available_room_goals(st_gate, fow)
    self.assertIn("PRESS_BUTTON", goals_gate)
    self.assertIn("ENTER_EXIT_DOOR", goals_gate)
    self.assertEqual(next_motor_step(st_gate, "PRESS_BUTTON", fow), ("walk_to", {"col": 7}))
    self.assertEqual(next_motor_step(st_gate, "ENTER_EXIT_DOOR", fow), ("enter_exit_door", {"col": 3}))

  def test_unarmed_guard_flee_and_guard_rooms_avoidance(self) -> None:
    fow = FogOfWarMap()
    fow.observe(_state(room=3, guard={"room": 3, "row": 2, "col": 5, "x": 128, "alive": True}))
    st_adjacent_room = _state(
        room=1, col=7, row=2, have_sword=0,
        grid=["W_________", "..........", ".........."],
        links={"left": 2, "right": 3, "up": 0, "down": 0},
    )
    goals = available_room_goals(st_adjacent_room, fow)
    self.assertIn("GO_LEFT", goals)
    self.assertNotIn("GO_RIGHT", goals)

    st_same_row = _state(
        room=3, col=3, row=2, have_sword=0,
        grid=["W_________", "..........", ".........."],
        links={"left": 1, "right": 0, "up": 0, "down": 0},
        guard={"room": 3, "row": 2, "col": 6, "x": 150, "alive": True},
    )
    goals_flee = available_room_goals(st_same_row, fow)
    self.assertEqual(list(goals_flee.keys()), ["FLEE_GUARD"])
    self.assertEqual(next_motor_step(st_same_row, "FLEE_GUARD", fow), ("walk_to", {"col": -1}))

    st_armed = _state(
        room=3, col=3, row=2, have_sword=1,
        guard={"room": 3, "row": 2, "col": 6, "x": 150, "alive": True},
    )
    self.assertIn("FIGHT_GUARD", available_room_goals(st_armed, fow))
    self.assertEqual(next_motor_step(st_armed, "FIGHT_GUARD", fow), ("fight_guard", {"max_sec": 25.0}))

  def test_multistep_walk_then_jump_and_policy_single_goal_bypass(self) -> None:
    st = _state(col=7, row=1, grid=["WWWWWWWWWW", "W.S.._...W", "WWWWWWWWWW"])
    self.assertEqual(next_motor_step(st, "PICKUP_SWORD"), ("walk_to", {"col": 6}))

    mock_client = mock.MagicMock()
    policy = RoomGoalsPolicy(client=mock_client)
    fow = FogOfWarMap()
    fow.observe(st)
    goal, conf, lat_ms, probs = policy.decide(st, {"PICKUP_SWORD": "Pick up sword"}, fow)
    self.assertEqual(goal, "PICKUP_SWORD")
    self.assertEqual(conf, 1.0)
    self.assertEqual(lat_ms, 0.0)
    self.assertEqual(probs, {"PICKUP_SWORD": 1.0})
    mock_client.decisions.create.assert_not_called()

  def test_execute_motor_step_sheathes_except_fight_and_unarmed_guard(self) -> None:
    bridge = mock.MagicMock()
    bridge.send_skill.return_value = {"status": "ok", "reason": "done"}
    st_sheathe = _state(have_sword=1, sword_drawn=2, col=2, row=2)
    execute_motor_step(bridge, "walk_to", {"col": 5}, st_sheathe)
    bridge.send_macro.assert_called_once_with("sheathe")

    bridge.reset_mock()
    execute_motor_step(bridge, "fight_guard", {"max_sec": 12.0}, st_sheathe)
    bridge.send_macro.assert_not_called()

    st_wall_drop = _state(room=15, col=5, row=2, grid=["P____P....", "P____PTT.P", "W..XDP_WWW"])
    with mock.patch("pop_agent.room_goals_policy.time.sleep"):
      res_drop = execute_motor_step(bridge, "safe_hang_drop", {"dir": "R"}, st_wall_drop)
      self.assertEqual(res_drop, "ok:step_drop")
      bridge.reset_mock()
      res_edge = execute_motor_step(bridge, "walk_to", {"col": -1}, _state(room=20, col=-1, row=0))
      self.assertEqual(res_edge, "reached:room_edge_step")
    bridge.send_events.assert_called_once()

    retry_client = mock.MagicMock()
    retry_client.decisions.create.side_effect = [
        RuntimeError("disconnect"),
        {"answers": {"goal": {"choice": "GO_LEFT", "confidence": 0.9, "probabilities": {"GO_LEFT": 0.9, "GO_RIGHT": 0.1}}}},
    ]
    retry_policy = RoomGoalsPolicy(client=retry_client)
    with mock.patch("pop_agent.room_goals_policy.time.sleep"):
      g_choice, _, _, _ = retry_policy.decide(_state(room=2), {"GO_LEFT": "L", "GO_RIGHT": "R"}, FogOfWarMap())
    self.assertEqual(g_choice, "GO_LEFT")
    self.assertEqual(retry_client.decisions.create.call_count, 2)

  def test_run_room_goals_loop_e2e_death_button_sword_guard_exit(self) -> None:
    s_dead = _state(room=1, col=4, row=2, alive=False)
    s_btn = _state(
        room=1, col=2, row=2,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "W..B....G."],
        links={"left": 0, "right": 2, "up": 0, "down": 0},
        gates=[{"row": 2, "col": 8, "tile_id": 4, "type": "gate", "is_open": False}],
    )
    s_btn_done = _state(
        room=1, col=3, row=2,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "W..B....O."],
        links={"left": 0, "right": 2, "up": 0, "down": 0},
        gates=[{"row": 2, "col": 8, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    s_rm2_sword = _state(
        room=2, col=1, row=2, have_sword=0,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "..S......."],
        links={"left": 1, "right": 3, "up": 0, "down": 0},
    )
    s_rm2_on_sword = _state(
        room=2, col=2, row=2, have_sword=0,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "..S......."],
        links={"left": 1, "right": 3, "up": 0, "down": 0},
    )
    s_rm2_armed = _state(
        room=2, col=2, row=2, have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", ".........."],
        links={"left": 1, "right": 3, "up": 0, "down": 0},
    )
    s_rm3_guard = _state(
        room=3, col=1, row=2, have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", ".......E.W"],
        links={"left": 2, "right": 0, "up": 0, "down": 0},
        guard={"room": 3, "row": 2, "col": 4, "x": 114, "hp": 2, "alive": True},
        gates=[{"row": 2, "col": 7, "tile_id": 16, "type": "exit_door", "is_open": True}],
    )
    s_rm3_exit = _state(
        room=3, col=4, row=2, have_sword=1,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", ".......E.W"],
        links={"left": 2, "right": 0, "up": 0, "down": 0},
        guard={"room": 3, "row": 2, "col": 4, "x": 114, "hp": 0, "alive": False},
        gates=[{"row": 2, "col": 7, "tile_id": 16, "type": "exit_door", "is_open": True}],
    )
    s_cleared = _state(room=3, col=7, row=2, level=2, have_sword=1)

    states = [
        s_dead, s_dead,
        s_btn, s_btn_done,
        s_btn_done, s_rm2_sword,
        s_rm2_sword, s_rm2_on_sword,
        s_rm2_on_sword, s_rm2_armed,
        s_rm2_armed, s_rm3_guard,
        s_rm3_guard, s_rm3_exit,
        s_rm3_exit, s_cleared,
    ]
    bridge = mock.MagicMock()
    bridge.base_url = "http://localhost:8765"
    bridge.get_state.side_effect = states
    bridge.send_skill.side_effect = [
        {"status": "ok", "reason": "reached"},
        {"status": "ok", "reason": "cross_room_R"},
        {"status": "ok", "reason": "reached"},
        {"status": "ok", "reason": "cross_room_R"},
        {"status": "ok", "reason": "guard_defeated"},
        {"status": "ok", "reason": "reached"},
    ]
    bridge.send_macro.return_value = {"status": "ok"}

    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = lambda **kw: SimpleNamespace(
        answers={
            "goal": SimpleNamespace(
                choice=(
                    "PRESS_BUTTON" if "PRESS_BUTTON" in kw["questions"]["goal"]["criteria"]
                    else "PICKUP_SWORD" if "PICKUP_SWORD" in kw["questions"]["goal"]["criteria"]
                    else "FIGHT_GUARD" if "FIGHT_GUARD" in kw["questions"]["goal"]["criteria"]
                    else "ENTER_EXIT_DOOR" if "ENTER_EXIT_DOOR" in kw["questions"]["goal"]["criteria"]
                    else "GO_RIGHT"
                ),
                confidence=0.95,
                probabilities={},
            )
        }
    )
    policy = RoomGoalsPolicy(client=mock_client)
    with mock.patch("pop_agent.room_goals_policy.time.sleep"):
      summary = run_room_goals_loop(bridge, policy, max_turns=20)

    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["deaths"], 1)
    self.assertEqual(summary["guards_defeated"], 1)
    self.assertEqual(summary["have_sword_start"], 0)
    self.assertEqual(summary["have_sword_end"], 1)
    self.assertEqual(summary["visited_rooms"], [1, 2, 3])
    self.assertEqual(summary["turns"], 8)

  def test_loose_floor_wait_and_ping_pong_and_failed_step_masking(self) -> None:
    # Turn 1: room 1 -> GO_RIGHT to room 2 (ping-pong A=1, B=2)
    # Turn 2..4: A->B->A->B triggers ping-pong masking of GO_LEFT in room 2
    # Turn 5: in room 2, GO_DOWN steps onto L on row 2, stays on L -> waits 0.6s and drops to room 4 (cleared level=2)
    s1 = _state(room=1, col=9, row=2, grid=["WWWWWWWWWW", "WWWWWWWWWW", ".........."], links={"left": 0, "right": 2, "up": 0, "down": 0})
    s2 = _state(
        room=2, col=0, row=2,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "...L......"],
        links={"left": 1, "right": 0, "up": 0, "down": 4},
        below_top_row="..._......",
    )
    s2_adj = _state(
        room=2, col=2, row=2,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "...L......"],
        links={"left": 1, "right": 0, "up": 0, "down": 4},
        below_top_row="..._......",
    )
    s2_on_l = _state(
        room=2, col=3, row=2,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "...L......"],
        links={"left": 1, "right": 0, "up": 0, "down": 4},
        below_top_row="..._......",
    )
    s_cleared = _state(room=4, col=3, row=0, level=2)
    bridge = mock.MagicMock()
    bridge.base_url = "http://localhost:8765"
    bridge.get_state.side_effect = [
        s2,        # init
        s2, s1,    # turn 1: rm2 -> rm1 (2 is new -> trace=[2])
        s1, s2,    # turn 2: rm1 -> rm2 (1 is new -> trace=[1])
        s2, s1,    # turn 3: rm2 -> rm1 (trace=[1, 2])
        s1, s2,    # turn 4: rm1 -> rm2 (trace=[1, 2, 1])
        s2, s2_adj,            # turn 5: rm2 (pp_turns=4) -> GO_DOWN walks to col=2
        s2_adj, s2_on_l, s_cleared,  # turn 6: steps onto col=3 L -> sleep(0.6) -> s_cleared!
    ]
    bridge.send_skill.return_value = {"status": "ok", "reason": "done"}
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = lambda **kw: SimpleNamespace(
        answers={"goal": SimpleNamespace(choice="GO_LEFT", confidence=0.9, probabilities={})}
    )
    policy = RoomGoalsPolicy(client=mock_client)
    with mock.patch("pop_agent.room_goals_policy.time.sleep") as mock_sleep:
      summary = run_room_goals_loop(bridge, policy, max_turns=10)

    self.assertTrue(summary["cleared"])
    mock_sleep.assert_any_call(0.6)

  def test_repeated_failed_step_and_wall_blocked_masking(self) -> None:
    s1 = _state(
        room=1, col=0, row=2,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", ".........."],
        links={"left": 2, "right": 3, "up": 0, "down": 0},
    )
    s_cleared = _state(room=3, col=0, row=2, level=2)
    bridge = mock.MagicMock()
    bridge.base_url = "http://localhost:8765"
    bridge.get_state.side_effect = [
        s1,      # init
        s1, s1,  # turn 1: GO_LEFT returns stopped:wall_blocked -> marks left exit blocked
        s1, s_cleared,  # turn 2: only GO_RIGHT remains -> clears
    ]
    bridge.send_skill.side_effect = [
        {"status": "stopped", "reason": "wall_blocked"},
        {"status": "ok", "reason": "cross_room_R"},
    ]
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = lambda **kw: SimpleNamespace(
        answers={"goal": SimpleNamespace(choice="GO_LEFT", confidence=0.9, probabilities={})}
    )
    policy = RoomGoalsPolicy(client=mock_client)
    summary = run_room_goals_loop(bridge, policy, max_turns=5)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["turns"], 2)

  def test_mid_fall_row_settling_and_overshoot_macro_step(self) -> None:
    s_falling = _state(room=7, col=3, row=3)
    s_c6 = _state(room=7, col=6, row=2, grid=["WWWWWWWWWW", "WWWW_.WWWW", "WWWW......"], gates=[])
    s_c4 = _state(room=7, col=4, row=2, grid=["WWWWWWWWWW", "WWWW_.WWWW", "WWWW......"], gates=[])
    s_c5 = _state(room=7, col=5, row=2, grid=["WWWWWWWWWW", "WWWW_.WWWW", "WWWW......"], gates=[])
    s_cleared = _state(room=7, col=4, row=1, level=2)
    # Place button at (1, 4), reachable via climb_ledge_L from (2, 5): walk_to(col=5)
    for st in (s_c6, s_c4, s_c5):
      st["grid"] = ["WWWWWWWWWW", "WWWWB_WWWW", "WWWW......"]
    bridge = mock.MagicMock()
    bridge.base_url = "http://localhost:8765"
    bridge.get_state.side_effect = [
        s_c6,                 # init
        s_falling, s_c6,      # turn 1: row=3 settles -> s_c6 -> walk_to(col=5) overshoots to c4
        s_c4,                 # post turn 1
        s_c4,                 # turn 2: last_walk=(7,2,5) triggers step_right macro -> reaches c5
        s_c5,                 # post turn 2
        s_c5, s_cleared,      # turn 3: climb_ledge_L reaches (1,4) -> cleared
    ]
    bridge.send_skill.return_value = {"status": "reached", "reason": "reached"}
    bridge.send_macro.return_value = {"status": "ok"}
    policy = RoomGoalsPolicy(client=mock.MagicMock())
    with mock.patch("pop_agent.room_goals_policy.time.sleep") as mock_sleep:
      summary = run_room_goals_loop(bridge, policy, max_turns=5)
    self.assertTrue(summary["cleared"])
    mock_sleep.assert_any_call(0.35)
    bridge.send_macro.assert_called_with("step_right")

  def test_cli_wires_room_goals_mode(self) -> None:
    if not cli.FLAGS.is_parsed():
      cli.FLAGS.mark_as_parsed()
    fake_summary = {"cleared": True, "turns": 5}
    with (
        flagsaver.flagsaver(mode="room_goals", max_turns=25, record_dir=""),
        mock.patch.object(cli, "RoomGoalsPolicy", return_value="fake-policy") as p_cls,
        mock.patch.object(cli, "run_room_goals_loop", return_value=fake_summary) as loop_fn,
    ):
      cli.run_cli(mock.MagicMock())
    p_cls.assert_called_once_with()
    loop_fn.assert_called_once()
    self.assertEqual(loop_fn.call_args.kwargs["max_turns"], 25)
    self.assertIsNone(loop_fn.call_args.kwargs["record_dir"])

  def test_pressing_button_with_already_open_gate_not_blacklisted_as_noop(self) -> None:
    s_open_pre = _state(
        room=12, col=6, row=0,
        grid=[".L_B__.P.O", "P..W__WWWW", "WWWWs_WWWW"],
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    s_open_post = _state(
        room=12, col=3, row=0,
        grid=[".L_B__.P.O", "P..W__WWWW", "WWWWs_WWWW"],
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    s_closed = _state(
        room=12, col=2, row=1,
        grid=[".__B__.P.G", "P..W__WWWW", "WWWWs_WWWW"],
        links={"left": 15, "right": 20, "up": 0, "down": 0},
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": False}],
    )
    s_cleared = _state(room=20, col=0, row=1, level=2)
    bridge = mock.MagicMock()
    bridge.base_url = "http://localhost:8765"
    bridge.get_state.side_effect = [
        s_open_pre,
        s_open_pre, s_open_post,  # turn 1: PRESS_BUTTON while gate already open
        s_closed, s_cleared,      # turn 2: gate closed -> PRESS_BUTTON MUST still be offered
    ]
    bridge.send_skill.side_effect = [{"status": "ok", "reason": "jumped"}, {"status": "ok", "reason": "climbed"}]
    mock_client = mock.MagicMock()
    seen_goals: list[list[str]] = []

    def _decide(**kw):
      seen_goals.append(sorted(kw["questions"]["goal"]["criteria"].keys()))
      return SimpleNamespace(answers={"goal": SimpleNamespace(choice="PRESS_BUTTON", confidence=0.95, probabilities={})})

    mock_client.decisions.create.side_effect = _decide
    summary = run_room_goals_loop(bridge, RoomGoalsPolicy(client=mock_client), max_turns=5)
    self.assertTrue(summary["cleared"])
    self.assertTrue(any("PRESS_BUTTON" in gs for gs in seen_goals))

  def test_noop_button_marked_when_closed_gate_remains_visible_despite_other_open_gate(self) -> None:
    s_rm8_pre = _state(
        room=8, col=9, row=0,
        grid=["G_____B..P", "WWWW..P.BW", "WWWWWWWWWW"],
        links={"left": 7, "right": 6, "up": 0, "down": 0},
        gates=[
            {"col": 0, "row": 0, "tile_id": 4, "type": "gate", "is_open": False},
            {"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True},
        ],
    )
    s_rm8_on_b = _state(
        room=8, col=6, row=0,
        grid=["G_____B..P", "WWWW..P.BW", "WWWWWWWWWW"],
        links={"left": 7, "right": 6, "up": 0, "down": 0},
        gates=[
            {"col": 0, "row": 0, "tile_id": 4, "type": "gate", "is_open": False},
            {"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True},
        ],
    )
    s_rm8_r1 = _state(
        room=8, col=6, row=1,
        grid=["G_____B..P", "WWWW..P.BW", "WWWWWWWWWW"],
        links={"left": 7, "right": 6, "up": 0, "down": 0},
        gates=[
            {"col": 0, "row": 0, "tile_id": 4, "type": "gate", "is_open": False},
            {"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True},
        ],
    )
    s_cleared = _state(room=8, col=8, row=1, level=2)
    bridge = mock.MagicMock()
    bridge.base_url = "http://localhost:8765"
    bridge.get_state.side_effect = [
        s_rm8_pre,
        s_rm8_pre, s_rm8_on_b,  # turn 1: walk to (0,6) B; closed gate at (0,0) didn't open -> marked noop!
        s_rm8_on_b, s_rm8_r1,   # turn 2: now PRESS_BUTTON routes via safe_hang_drop_L to (1,8) B!
        s_rm8_r1, s_cleared,    # turn 3: walk_to(8) -> cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "reached", "reason": "reached"},
        {"status": "ok", "reason": "dropped"},
        {"status": "reached", "reason": "reached"},
    ]
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = lambda **kw: SimpleNamespace(
        answers={"goal": SimpleNamespace(choice="PRESS_BUTTON", confidence=0.95, probabilities={})}
    )
    summary = run_room_goals_loop(bridge, RoomGoalsPolicy(client=mock_client), max_turns=5)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["turns"], 3)

  def test_neighbor_border_closed_gate_does_not_blacklist_room_button_as_noop(self) -> None:
    s_rm8_open_border_g = _state(
        room=8, col=9, row=0,
        grid=["______B..O", "TT.L_.PB.W", "WWW__WWWWW"],
        links={"left": 7, "right": 6, "up": 0, "down": 0},
        left_edge_col="GWW",
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    s_rm8_on_b = _state(
        room=8, col=6, row=0,
        grid=["______B..O", "TT.L_.PB.W", "WWW__WWWWW"],
        links={"left": 7, "right": 6, "up": 0, "down": 0},
        left_edge_col="GWW",
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    s_rm8_closed = _state(
        room=8, col=5, row=1,
        grid=["______B..G", "TT.L_.PB.W", "WWW__WWWWW"],
        links={"left": 7, "right": 6, "up": 0, "down": 0},
        left_edge_col="GWW",
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": False}],
    )
    s_cleared = _state(room=8, col=6, row=0, level=2)
    bridge = mock.MagicMock()
    bridge.base_url = "http://localhost:8765"
    bridge.get_state.side_effect = [
        s_rm8_open_border_g,
        s_rm8_open_border_g, s_rm8_on_b,  # turn 1: presses (0,6) B while left_edge_col=="GWW" and (0,9) open
        s_rm8_closed, s_cleared,          # turn 2: (0,9) closed -> PRESS_BUTTON must climb to (0,6), not be noop
    ]
    bridge.send_skill.side_effect = [{"status": "reached", "reason": "reached"}, {"status": "ok", "reason": "climbed"}]
    mock_client = mock.MagicMock()
    seen_goals: list[list[str]] = []

    def _decide(**kw):
      seen_goals.append(sorted(kw["questions"]["goal"]["criteria"].keys()))
      return SimpleNamespace(answers={"goal": SimpleNamespace(choice="PRESS_BUTTON", confidence=0.95, probabilities={})})

    mock_client.decisions.create.side_effect = _decide
    summary = run_room_goals_loop(bridge, RoomGoalsPolicy(client=mock_client), max_turns=5)
    self.assertTrue(summary["cleared"])
    self.assertTrue(any("PRESS_BUTTON" in gs for gs in seen_goals))

    # Right after pressing (8,0,6) while (8,0,9) is open and left_edge_col=="GWW",
    # PRESS_BUTTON must be suppressed at (8,0,6) so Kid does not loop already_at_col.
    fow_after = FogOfWarMap()
    fow_after.observe(s_rm8_on_b)
    fow_after.record_button_pressed(8, 0, 6, opened_gate=True)
    self.assertNotEqual(
        available_room_goals(s_rm8_on_b, fow_after).get("PRESS_BUTTON"),
        "Press switch button at (r=0, c=6)",
    )
    fow_after.record_button_pressed(8, 1, 7, opened_gate=False)
    self.assertNotIn("PRESS_BUTTON", available_room_goals(s_rm8_on_b, fow_after))

  def test_closed_exit_door_with_button_keeps_target_dir_empty_and_recovers_climb(self) -> None:
    s_rm6 = _state(
        room=6, col=5, row=0, have_sword=1,
        grid=["T.B_P..T.P", "WWW_WWWWWW", "WWWssWWWWW"],
        links={"left": 8, "right": 2, "up": 5, "down": 0},
    )
    s_rm9_start = _state(
        room=9, col=5, row=1, have_sword=1,
        grid=["B________W", "P.TEET...W", "WWWWWWWWWW"],
        links={"left": 3, "right": 0, "up": 0, "down": 0},
        left_edge_col="WPW",
        gates=[
            {"col": 3, "row": 1, "tile_id": 16, "type": "exit_door", "is_open": False},
            {"col": 4, "row": 1, "tile_id": 17, "type": "exit_door", "is_open": False},
        ],
    )
    s_overshot = _state(
        room=9, col=0, row=1, have_sword=1,
        grid=["B________W", "P.TEET...W", "WWWWWWWWWW"],
        links={"left": 3, "right": 0, "up": 0, "down": 0},
        left_edge_col="WPW",
        gates=s_rm9_start["gates"],
    )
    s_overshot["kid"]["dir"] = "L"
    s_launch = _state(
        room=9, col=1, row=1, have_sword=1,
        grid=["B________W", "P.TEET...W", "WWWWWWWWWW"],
        links={"left": 3, "right": 0, "up": 0, "down": 0},
        left_edge_col="WPW",
        gates=s_rm9_start["gates"],
    )
    s_on_btn_open = _state(
        room=9, col=0, row=0, have_sword=1,
        grid=["B________W", "P.TEET...W", "WWWWWWWWWW"],
        links={"left": 3, "right": 0, "up": 0, "down": 0},
        left_edge_col="WPW",
        gates=[
            {"col": 3, "row": 1, "tile_id": 16, "type": "exit_door", "is_open": True},
            {"col": 4, "row": 1, "tile_id": 17, "type": "exit_door", "is_open": False},
        ],
    )
    s_cleared = _state(room=9, col=3, row=1, level=2, have_sword=1)

    fow = FogOfWarMap()
    fow.observe(s_rm6)
    fow.observe(s_rm9_start)
    self.assertEqual(fow.recommended_exit_dir(9, 1), "")

    bridge = mock.MagicMock()
    bridge.base_url = "http://localhost:8765"
    bridge.get_state.side_effect = [
        s_rm9_start,
        s_rm9_start, s_overshot,     # turn 1: walk_to(1) overshoots to col=0 facing L
        s_overshot, s_launch,        # turn 2: turns R + steps R into col=1
        s_launch, s_on_btn_open,     # turn 3: climb_ledge(L) opens tile_id=16 (tile_id=17 stays False)
        s_on_btn_open, s_cleared,    # turn 4: PRESS_BUTTON suppressed -> ENTER_EXIT_DOOR clears
    ]
    bridge.send_skill.side_effect = [
        {"status": "reached", "reason": "reached"},
        {"status": "ok", "reason": "climbed"},
        {"status": "ok", "reason": "dropped"},
    ]
    bridge.send_macro.return_value = {"status": "ok"}

    mock_client = mock.MagicMock()
    seen_prompts: list[str] = []
    seen_criteria: list[list[str]] = []

    def _decide(**kw):
      seen_prompts.append(kw["input"])
      keys = sorted(kw["questions"]["goal"]["criteria"].keys())
      seen_criteria.append(keys)
      choice = "ENTER_EXIT_DOOR" if "ENTER_EXIT_DOOR" in keys else "PRESS_BUTTON"
      return SimpleNamespace(answers={"goal": SimpleNamespace(choice=choice, confidence=0.95, probabilities={})})

    mock_client.decisions.create.side_effect = _decide
    with mock.patch("pop_agent.room_goals_policy.time.sleep"):
      summary = run_room_goals_loop(bridge, RoomGoalsPolicy(client=mock_client), max_turns=6)

    self.assertTrue(summary["cleared"])
    self.assertEqual(bridge.send_macro.call_count, 2)  # turned right + stepped right
    self.assertTrue(all("target_exit_dir: none" in p for p in seen_prompts))
    self.assertIn("approach_PRESS_BUTTON:walk_to", seen_prompts[1])
    self.assertNotIn("PRESS_BUTTON", seen_criteria[-1])

  def test_open_timed_gate_prioritizes_exit_dir_and_allows_standing_jump_over_loose_pit(self) -> None:
    st_rm7 = _state(
        room=7, col=4, row=0, have_sword=1,
        grid=["__B.PL_PTO", "T.P.P__WWW", "WWWLP..P.W"],
        links={"left": 20, "right": 8, "up": 17, "down": 14},
        gates=[{"col": 9, "row": 0, "tile_id": 4, "type": "gate", "is_open": True}],
    )
    fow = FogOfWarMap()
    fow.observe(st_rm7)
    self.assertEqual(fow.recommended_exit_dir(7, 1), "RIGHT")
    self.assertEqual(next_motor_step(st_rm7, "GO_RIGHT", fow), ("standing_jump", {"dir": "R"}))

    bridge = mock.MagicMock()
    st_wrapped_edge = _state(room=20, col=9, row=0, grid=["__________", "T.T.bL.B..", "WWWWW_WWWW"])
    st_wrapped_edge["kid"]["x"] = 54
    with mock.patch("pop_agent.room_goals_policy.time.sleep"):
      res = execute_motor_step(bridge, "safe_hang_drop", {"dir": "R"}, st_wrapped_edge)
    self.assertEqual(res, "ok:step_drop")
    bridge.send_skill.assert_not_called()
    bridge.send_events.assert_called_once()

    fow = FogOfWarMap()
    fow.observe(st_rm7)
    exported = fow.to_dict()
    self.assertEqual(exported["visited_rooms"], [7])
    self.assertEqual(exported["rooms"]["7"]["grid"], st_rm7["grid"])
    self.assertIn("right", exported["rooms"]["7"]["open_exits"])

    with tempfile.TemporaryDirectory() as tmpdir:
      rec_dir = Path(tmpdir) / "goal_rg_l1_rec"
      st_done = _state(room=7, col=4, row=0, level=2, have_sword=1)
      b2 = mock.MagicMock()
      b2.base_url = "http://localhost:8765"
      b2.get_state.side_effect = [st_rm7, st_rm7, st_done]
      b2.send_skill.return_value = {"status": "ok", "reason": "done"}
      c2 = mock.MagicMock()
      c2.decisions.create.return_value = {"answers": {"goal": {"choice": "GO_RIGHT", "confidence": 0.9, "probabilities": {}}}}
      with mock.patch("pop_agent.room_goals_policy.BackgroundFrameRecorder") as rec_cls:
        rec_cls.return_value.__enter__.return_value.frames_saved = 0
        run_room_goals_loop(b2, RoomGoalsPolicy(client=c2), max_turns=2, record_dir=rec_dir)
      map_file = Path(tmpdir) / "level1_discovered_map.json"
      self.assertTrue(map_file.is_file())
      self.assertEqual(json.loads(map_file.read_text())["visited_rooms"], [7])

  def test_armed_guard_combat_priority_and_no_sheathe_safety(self) -> None:
    st_armed = _state(
        room=4, col=6, row=1, have_sword=1, sword_drawn=2,
        grid=["W_________", "P..T.T.__.", "W_.P..PDDW"],
        links={"left": 6, "right": 5, "up": 0, "down": 10},
        guard={"room": 4, "row": 1, "col": -1, "x": 78, "hp": 3, "alive": True},
    )
    goals = available_room_goals(st_armed)
    self.assertEqual(list(goals.keys()), ["FIGHT_GUARD"])
    self.assertEqual(next_motor_step(st_armed, "FIGHT_GUARD"), ("fight_guard", {"max_sec": 25.0}))

    bridge = mock.MagicMock()
    bridge.send_skill.return_value = {"status": "ok", "reason": "done"}
    execute_motor_step(bridge, "walk_to", {"col": 8}, st_armed)
    bridge.send_macro.assert_not_called()

    # Even if fight_guard times out once, FIGHT_GUARD stays unblocked and never switches to sheathe + walk.
    st_dead = _state(
        room=4, col=4, row=1, have_sword=1, sword_drawn=2,
        grid=["W_________", "P..T.T.__.", "W_.P..PDDW"],
        links={"left": 6, "right": 5, "up": 0, "down": 10},
        guard={"room": 4, "row": 1, "col": 2, "x": 108, "hp": 0, "alive": False},
    )
    st_done = _state(room=4, col=4, row=1, level=3, have_sword=1)
    b2 = mock.MagicMock()
    b2.base_url = "http://localhost:8765"
    b2.get_state.side_effect = [
        st_armed,
        st_armed, st_armed,  # turn 1: fight_guard times out (same pos/x)
        st_armed, st_dead,   # turn 2: must retry fight_guard, not get blocked
        st_done,
    ]
    b2.send_skill.side_effect = [
        {"status": "timeout", "reason": "timeout"},
        {"status": "ok", "reason": "guard_defeated"},
    ]
    c2 = mock.MagicMock()
    summary = run_room_goals_loop(b2, RoomGoalsPolicy(client=c2), max_turns=3)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["guards_defeated"], 1)
    self.assertEqual(b2.send_skill.call_count, 2)
    b2.send_macro.assert_not_called()
    c2.decisions.create.assert_not_called()

  def test_mid_air_pit_settling_waits_before_computing_goals(self) -> None:
    grid = ["W_.WWWWWWW", "W.WWWWWWWW", "WWWWWWWWWW"]
    st_mid_pit = _state(
        room=10, col=1, row=0, grid=grid,
        links={"left": 0, "right": 0, "up": 4, "down": 0}, above_bottom_row="W._WWWWWWW",
    )
    st_mid_pit["kid"]["action"] = 3
    st_landed = _state(
        room=10, col=1, row=1, grid=grid,
        links={"left": 0, "right": 0, "up": 4, "down": 0}, above_bottom_row="W._WWWWWWW",
    )
    st_r0c2 = _state(
        room=10, col=2, row=0, grid=grid,
        links={"left": 0, "right": 0, "up": 4, "down": 0}, above_bottom_row="W._WWWWWWW",
    )
    st_done = _state(room=4, col=1, row=2, level=3)
    bridge = mock.MagicMock()
    bridge.base_url = "http://localhost:8765"
    bridge.get_state.side_effect = [st_mid_pit, st_mid_pit, st_landed, st_r0c2, st_r0c2, st_done]
    bridge.send_skill.return_value = {"status": "ok", "reason": "climbed"}
    policy = RoomGoalsPolicy(client=mock.MagicMock())
    with mock.patch("pop_agent.room_goals_policy.time.sleep") as mock_sleep:
      summary = run_room_goals_loop(bridge, policy, max_turns=3)
    self.assertTrue(summary["cleared"])
    mock_sleep.assert_any_call(0.35)


if __name__ == "__main__":
  absltest.main()
