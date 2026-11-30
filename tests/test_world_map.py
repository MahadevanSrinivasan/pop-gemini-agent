"""Deterministic offline unit tests for pop_agent.world_map."""

from absl.testing import absltest
from absl.testing import parameterized

from pop_agent.world_map import FogOfWarMap
from pop_agent.world_map import find_climbable_ledges
from pop_agent.world_map import is_row_path_clear
from pop_agent.world_map import pit_has_spikes_below
from pop_agent.world_map import structural_blocked_actions


def _room_state(
    room: int,
    links: dict[str, int] | None = None,
    grid: list[str] | None = None,
    gates: list[dict[str, object]] | None = None,
    have_sword: int = 0,
    guard: dict[str, object] | None = None,
    below_top_row: str = "..........",
    above_bottom_row: str = "",
) -> dict[str, object]:
  """Builds a minimal deterministic /state payload for FogOfWarMap tests."""
  default_grid = ["W_________", "..........", "W........W"]
  return {
      "drawn_room": room,
      "have_sword": have_sword,
      "room_links": links or {"left": 0, "right": 0, "up": 0, "down": 0},
      "above_bottom_row": above_bottom_row,
      "below_top_row": below_top_row,
      "grid": grid or default_grid,
      "gates": gates or [],
      "guard": guard or {"room": 0, "col": 0, "row": 0, "alive": False},
  }


class FogOfWarMapTest(parameterized.TestCase):
  """Tests for FogOfWarMap observation, frontier BFS, and stall tracking."""

  def test_observe_records_room_telemetry_and_turn_counts(self) -> None:
    fow = FogOfWarMap()
    s1 = _room_state(
        room=1,
        links={"left": 5, "right": 0, "up": 0, "down": 2},
        grid=["W_________", "..B.......", "W........W"],
        gates=[{"row": 1, "col": 8, "type": "gate", "is_open": False}],
        below_top_row="WW......WW",
    )
    fow.observe(s1)
    fow.observe(s1)
    self.assertEqual(fow.visited_rooms, [1])
    self.assertEqual(fow.visit_counts, {1: 2})
    self.assertEqual(fow.turns_in_current_room, 2)
    rm1 = fow.get_room(1)
    self.assertIsNotNone(rm1)
    assert rm1 is not None
    self.assertEqual(rm1["below_top_row"], "WW......WW")
    self.assertEqual(rm1["buttons"], [(1, 2)])
    self.assertEqual(rm1["non_exit_gates"], [(1, 8, False)])

    s2 = _room_state(room=2, links={"left": 3, "right": 1, "up": 1, "down": 0})
    fow.observe(s2)
    self.assertEqual(fow.turns_in_current_room, 1)
    self.assertEqual(fow.visit_counts, {1: 2, 2: 1})
    self.assertIsNone(fow.get_room(99))

  @parameterized.named_parameters(
      dict(
          testcase_name="room1_both_unexplored",
          links={"left": 5, "right": 0, "up": 0, "down": 2},
          visited_extra=None,
          expected=["left", "down"],
      ),
      dict(
          testcase_name="room1_down_visited",
          links={"left": 5, "right": 0, "up": 0, "down": 2},
          visited_extra=2,
          expected=["left"],
      ),
  )
  def test_unexplored_neighbors(
      self, links: dict[str, int], visited_extra: int | None, expected: list[str]
  ) -> None:
    fow = FogOfWarMap()
    fow.observe(_room_state(room=1, links=links, grid=["W_________", "..........", "W...._...W"]))
    if visited_extra is not None:
      fow.observe(_room_state(room=visited_extra))
    self.assertEqual(fow.unexplored_neighbors(1), expected)
    self.assertEqual(fow.unexplored_neighbors(99), [])

  def test_frontier_summary_bfs_routes_over_visited_rooms_and_warns_stall(self) -> None:
    fow = FogOfWarMap()
    # Room 1 links left->5 (visited, has sword), down->2 (visited, has unexplored left->3)
    rm1_grid = ["W_________", "..........", "W...._...W"]
    fow.observe(_room_state(room=1, links={"left": 5, "right": 0, "up": 0, "down": 2}, grid=rm1_grid))
    fow.observe(
        _room_state(
            room=5,
            links={"left": 0, "right": 1, "up": 0, "down": 0},
            grid=["W_________", "..S.......", "WWWWWWWWWW"],
        )
    )
    fow.observe(
        _room_state(
            room=2,
            links={"left": 3, "right": 0, "up": 1, "down": 0},
            gates=[{"row": 1, "col": 5, "type": "exit_door", "is_open": False}],
            guard={"room": 2, "col": 6, "row": 1, "alive": True},
        )
    )
    # Return to room 1 and stay 8 turns to trigger stall warning.
    for _ in range(8):
      fow.observe(_room_state(room=1, links={"left": 5, "right": 0, "up": 0, "down": 2}, grid=rm1_grid))

    summary_unarmed = fow.frontier_summary(current_room=1, have_sword=0, per_room_stall_limit=8)
    self.assertIn("room_turns=8/8", summary_unarmed)
    self.assertIn("STALL_WARNING: 8/8 turns in rm1", summary_unarmed)
    self.assertIn("Sword(S)@rm5: go left", summary_unarmed)
    self.assertIn("Avoid Guard@rm[2] while unarmed", summary_unarmed)
    # Armed: BFS now enters rm2 and surfaces unexplored exit left->3 and closed exit door.
    summary_armed = fow.frontier_summary(current_room=1, have_sword=1, per_room_stall_limit=8)
    self.assertIn("go down (via down:2) -> rm2[left->3]", summary_armed)
    self.assertIn("Exit(E_closed)@rm2: go down", summary_armed)

  @parameterized.named_parameters(
      dict(
          testcase_name="left_wall_above_dot",
          col=0,
          grid=["._WWWW_WWW", "W........W", "WWWWWWWWWW"],
          expected="(r=0 c=0 -> climb_ledge_L from c=1)",
      ),
      dict(
          testcase_name="left_pillar_above_pillar",
          col=1,
          grid=["P_WWWW_WWW", "P........W", "WWWWWWWWWW"],
          expected="(r=0 c=0 -> climb_ledge_L from c=1)",
      ),
      dict(
          testcase_name="right_wall_above_pillar",
          col=9,
          grid=["WWWWWWWW_P", "W........W", "WWWWWWWWWW"],
          expected="(r=0 c=9 -> climb_ledge_R from c=8)",
      ),
  )
  def test_find_climbable_ledges_detects_edge_ledges_over_wall_or_pillar(
      self, col: int, grid: list[str], expected: str
  ) -> None:
    state = {"kid": {"row": 1, "col": col}, "grid": grid}
    self.assertIn(expected, find_climbable_ledges(state))

  def test_find_climbable_ledges_detects_boundary_ledges(self) -> None:
    # Room 2 style: left headroom '_', floor 'T' at col=0, left_edge_col[0] == 'P'.
    left_boundary = {
        "kid": {"row": 1, "col": 5},
        "grid": ["__WWWW__WW", "T.PT.PD.P.", "WWWWWWWWWW"],
        "left_edge_col": "PWW",
        "right_edge_col": "WPW",
        "room_links": {"left": 6, "right": 3, "up": 1, "down": 0},
    }
    ledges_l = find_climbable_ledges(left_boundary)
    self.assertIn("(r=0 c=-1(left_edge) -> climb_ledge_L from c=0)", ledges_l)
    blocked_l = structural_blocked_actions(left_boundary)
    self.assertNotIn("climb_ledge_L", blocked_l)
    self.assertIn("climb_ledge_R", blocked_l)

    # Mirror right boundary ledge: right headroom '_', floor '.' at col=9, right_edge_col[0] == '.'.
    right_boundary = {
        "kid": {"row": 1, "col": 4},
        "grid": ["WWWWWWWW__", ".........T", "WWWWWWWWWW"],
        "left_edge_col": "WWW",
        "right_edge_col": ".WW",
        "room_links": {"left": 1, "right": 4, "up": 0, "down": 0},
    }
    ledges_r = find_climbable_ledges(right_boundary)
    self.assertIn("(r=0 c=10(right_edge) -> climb_ledge_R from c=9)", ledges_r)
    self.assertNotIn("climb_ledge_R", structural_blocked_actions(right_boundary))

    # Non-walkable edge ('W', '_', 's', 'G') must NOT produce a boundary ledge.
    wall_edge = {**left_boundary, "left_edge_col": "WWW"}
    self.assertEqual(find_climbable_ledges(wall_edge), [])
    self.assertIn("climb_ledge_L", structural_blocked_actions(wall_edge))

    gate_edge = {**left_boundary, "left_edge_col": "GWW", "grid": ["G_WWWW_WWW", "T.........", "WWWWWWWWWW"]}
    self.assertEqual(find_climbable_ledges(gate_edge), [])
    self.assertIn("climb_ledge_L", structural_blocked_actions(gate_edge))

    # Open border gate ('O') IS climbable!
    open_gate_edge = {
        "kid": {"row": 1, "col": 0},
        "grid": ["_.........", "........B.", "WWWWWWWWWW"],
        "left_edge_col": "OWW",
        "right_edge_col": "WWW",
        "room_links": {"left": 7, "right": 9, "up": 0, "down": 0},
    }
    open_ledges = find_climbable_ledges(open_gate_edge)
    self.assertIn("(r=0 c=-1(left_edge) -> climb_ledge_L from c=0)", open_ledges)
    self.assertNotIn("climb_ledge_L", structural_blocked_actions(open_gate_edge))

  def test_mark_exit_blocked_hides_frontier_and_marks_summary(self) -> None:
    fow = FogOfWarMap()
    fow.observe(_room_state(room=1, links={"left": 5, "right": 2, "up": 0, "down": 0}))
    fow.observe(_room_state(room=2, links={"left": 1, "right": 3, "up": 0, "down": 0}))
    fow.mark_exit_blocked(1, 1, "left")
    fow.mark_exit_blocked(2, 1, "R")

    self.assertEqual(fow.unexplored_neighbors(1), [])
    self.assertEqual(fow.unexplored_neighbors(2), [])
    summary = fow.frontier_summary(current_room=1, have_sword=0)
    self.assertIn("left->5(BLOCKED)", summary)
    self.assertIn("right->3(BLOCKED)", summary)
    self.assertIn("frontier_exits: none", summary)

  def test_per_row_exit_blocking_keeps_open_row_in_frontier_and_bfs(self) -> None:
    fow = FogOfWarMap()
    fow.observe(
        _room_state(
            room=1,
            links={"left": 5, "right": 0, "up": 0, "down": 0},
            grid=["___.....WW", "G.........", "W........W"],
        )
    )
    fow.mark_exit_blocked(1, 1, "left")
    self.assertEqual(fow.unexplored_neighbors(1), ["left"])
    summary = fow.frontier_summary(current_room=1, have_sword=0)
    self.assertIn("left(r0)->5(NEW)", summary)
    self.assertIn("here@rm1: left(r0)->5", summary)
    self.assertNotIn("left->5(BLOCKED)", summary)

    # Visiting room 5 and routing via row 0 works while row 1 is blocked.
    fow.observe(_room_state(room=5, links={"left": 0, "right": 1, "up": 0, "down": 0}, grid=["..........", "..S.......", "WWWWWWWWWW"]))
    summary_with_sword = fow.frontier_summary(current_room=1, have_sword=0)
    self.assertIn("Sword(S)@rm5: go left", summary_with_sword)

    # Once row 0 is also blocked, left is completely blocked.
    fow.mark_exit_blocked(1, 0, "left")
    self.assertIn("left->5(BLOCKED)", fow.frontier_summary(current_room=1, have_sword=0))

  def test_fatal_pits_memory_records_and_queries_per_room_row(self) -> None:
    fow = FogOfWarMap()
    fow.observe(_room_state(room=8, links={"left": 1, "right": 9, "up": 0, "down": 0}))
    fow.record_fatal_action(8, 2, "safe_hang_drop_R")
    self.assertIn((8, 2, "safe_hang_drop_R"), fow.fatal_pits)
    self.assertEqual(fow.fatal_actions_for(8, 2), {"safe_hang_drop_R"})
    self.assertEqual(fow.fatal_actions_for(8, 1), set())
    summary = fow.frontier_summary(current_room=8, have_sword=0)
    self.assertIn("fatal=[r2:safe_hang_drop_R]", summary)

  def test_structural_blocked_actions_masks_unarmed_guard_room_at_col_5_and_4(self) -> None:
    state_r5 = {
        "have_sword": 0,
        "kid": {"row": 1, "col": 5},
        "grid": ["__________", "..........", "WWWWWWWWWW"],
        "room_links": {"left": 1, "right": 3, "up": 0, "down": 0},
    }
    blocked_r5 = structural_blocked_actions(state_r5, guard_rooms=[3])
    for act in (
        "walk_right",
        "step_to_edge_R",
        "running_jump_R",
        "climb_ledge_R",
        "standing_jump_R",
        "safe_hang_drop_R",
    ):
      self.assertIn(act, blocked_r5)

    state_r4 = {**state_r5, "kid": {"row": 1, "col": 4}}
    self.assertNotIn("walk_right", structural_blocked_actions(state_r4, guard_rooms=[3]))

    state_l4 = {
        "have_sword": 0,
        "kid": {"row": 1, "col": 4},
        "grid": ["__________", "..........", "WWWWWWWWWW"],
        "room_links": {"left": 2, "right": 5, "up": 0, "down": 0},
    }
    blocked_l4 = structural_blocked_actions(state_l4, guard_rooms=[2])
    for act in (
        "walk_left",
        "step_to_edge_L",
        "running_jump_L",
        "climb_ledge_L",
        "standing_jump_L",
        "safe_hang_drop_L",
    ):
      self.assertIn(act, blocked_l4)

    state_l5 = {**state_l4, "kid": {"row": 1, "col": 5}}
    self.assertNotIn("walk_left", structural_blocked_actions(state_l5, guard_rooms=[2]))

  def test_structural_blocked_actions_masks_hang_drop_without_pit_and_climb_without_ledge(self) -> None:
    # Solid row 1 (no pits) and solid W ceiling -> both safe_hang_drop_* and climb_ledge_* masked.
    solid_state = {
        "have_sword": 0,
        "kid": {"row": 1, "col": 4},
        "grid": ["WWWWWWWWWW", "W........W", "WWWWWWWWWW"],
        "room_links": {"left": 1, "right": 2, "up": 0, "down": 0},
    }
    blocked = structural_blocked_actions(solid_state)
    for act in ("safe_hang_drop_L", "safe_hang_drop_R", "climb_ledge_L", "climb_ledge_R"):
      self.assertIn(act, blocked)

    # Pit only on right (c=7 >= col=4), ledge only on left (r=0 c=0 -> climb_ledge_L from c=1).
    asymmetric_state = {
        "have_sword": 0,
        "kid": {"row": 1, "col": 4},
        "grid": ["._WWWWWWWW", "W......_.W", "WWWWWWWWWW"],
        "room_links": {"left": 1, "right": 2, "up": 0, "down": 0},
    }
    blocked_asym = structural_blocked_actions(asymmetric_state)
    self.assertIn("safe_hang_drop_L", blocked_asym)
    self.assertNotIn("safe_hang_drop_R", blocked_asym)
    self.assertNotIn("climb_ledge_L", blocked_asym)
    self.assertIn("climb_ledge_R", blocked_asym)

    # Ledge above whose launch_c is a pit '_' is NOT climbable.
    pit_under_headroom = {
        "have_sword": 0,
        "kid": {"row": 1, "col": 4},
        "grid": ["._WWWWWWWW", "W_.......W", "WWWWWWWWWW"],
        "room_links": {"left": 1, "right": 2, "up": 0, "down": 0},
    }
    self.assertEqual(find_climbable_ledges(pit_under_headroom), [])
    self.assertIn("climb_ledge_L", structural_blocked_actions(pit_under_headroom))

  @parameterized.named_parameters(
      dict(testcase_name="clear_floor", row_str="W.B.....W", start=5, end=2, expected=True),
      dict(testcase_name="same_col", row_str="W.B.....W", start=2, end=2, expected=True),
      dict(testcase_name="pit_between", row_str="W.B._...W", start=6, end=2, expected=False),
      dict(testcase_name="spikes_between", row_str="W.B.s...W", start=6, end=2, expected=False),
      dict(testcase_name="pit_outside_range", row_str="W.B..._.W", start=5, end=2, expected=True),
  )
  def test_is_row_path_clear(
      self, row_str: str, start: int, end: int, expected: bool
  ) -> None:
    self.assertEqual(is_row_path_clear(row_str, start, end), expected)

  def test_structural_blocked_actions_masks_targets_across_pit_or_spikes(self) -> None:
    # Pit between Kid (col 7) and button B (col 2) -> press_button blocked.
    state_pit = _room_state(room=4, grid=["__________", "W.B.._....", "WWWWWWWWWW"], have_sword=0)
    state_pit["kid"] = {"row": 1, "col": 7}
    blocked_pit = structural_blocked_actions(state_pit)
    self.assertIn("press_button", blocked_pit)
    self.assertIn("pickup_sword", blocked_pit)
    self.assertIn("enter_exit_door", blocked_pit)

    # Once Kid crosses the pit to col 4 -> press_button is directly reachable!
    state_across = {**state_pit, "kid": {"row": 1, "col": 4}}
    self.assertNotIn("press_button", structural_blocked_actions(state_across))

    # Spikes between Kid (col 2) and Sword (col 7) -> pickup_sword blocked; across -> unblocked.
    state_spikes = _room_state(room=6, grid=["__________", "W....s.S..", "WWWWWWWWWW"], have_sword=0)
    state_spikes["kid"] = {"row": 1, "col": 2}
    self.assertIn("pickup_sword", structural_blocked_actions(state_spikes))
    state_spikes["kid"] = {"row": 1, "col": 6}
    self.assertNotIn("pickup_sword", structural_blocked_actions(state_spikes))

    # Open exit door blocked across pit, allowed when clear.
    state_exit = _room_state(
        room=9,
        grid=["__________", "W.._...EE.", "WWWWWWWWWW"],
        gates=[{"row": 1, "col": 7, "tile_id": 16, "type": "exit_door", "is_open": True}],
        have_sword=1,
    )
    state_exit["kid"] = {"row": 1, "col": 1}
    self.assertIn("enter_exit_door", structural_blocked_actions(state_exit))
    state_exit["kid"] = {"row": 1, "col": 5}
    self.assertNotIn("enter_exit_door", structural_blocked_actions(state_exit))

  @parameterized.named_parameters(
      dict(
          testcase_name="room8_6_tile_chasm_left_masks_both_jumps",
          row=0,
          col=6,
          grid=["______B..G", "W........W", "WWWWWWWWWW"],
          left_edge="GWW",
          right_edge="GWW",
          expected_blocked={"running_jump_L", "standing_jump_L"},
          expected_allowed={"safe_hang_drop_L", "running_jump_R", "standing_jump_R"},
      ),
      dict(
          testcase_name="4_tile_chasm_right_masks_both_jumps",
          row=0,
          col=4,
          grid=["W....____.", "W........W", "WWWWWWWWWW"],
          left_edge="WWW",
          right_edge="WWW",
          expected_blocked={"running_jump_R", "standing_jump_R"},
          expected_allowed={"safe_hang_drop_R", "running_jump_L", "standing_jump_L"},
      ),
      dict(
          testcase_name="room1_3_tile_chasm_left_masks_only_standing_jump",
          row=0,
          col=5,
          grid=["___.....WW", "G........W", "W........W"],
          left_edge="OWW",
          right_edge="WWW",
          expected_blocked={"standing_jump_L"},
          expected_allowed={"running_jump_L"},
      ),
      dict(
          testcase_name="room1_3_tile_chasm_into_closed_gate_masks_both_jumps",
          row=0,
          col=5,
          grid=["___.....WW", "G........W", "W........W"],
          left_edge="GWW",
          right_edge="WWW",
          expected_blocked={"running_jump_L", "standing_jump_L"},
          expected_allowed=set(),
      ),
      dict(
          testcase_name="wall_backed_spike_pit_right_masks_both_jumps",
          row=0,
          col=3,
          grid=["W.....sW..", "WWWWWWWWWW", "WWWWWWWWWW"],
          left_edge="WWW",
          right_edge="WWW",
          expected_blocked={"running_jump_R", "standing_jump_R"},
          expected_allowed=set(),
      ),
      dict(
          testcase_name="closed_gate_backed_pit_left_masks_both_jumps",
          row=1,
          col=6,
          grid=["WWWWWWWWWW", "W.G_....WW", "WWWWWWWWWW"],
          left_edge="WWW",
          right_edge="WWW",
          expected_blocked={"running_jump_L", "standing_jump_L"},
          expected_allowed=set(),
      ),
      dict(
          testcase_name="border_wall_backed_spike_pit_right_masks_both_jumps",
          row=0,
          col=6,
          grid=["W......._s", "WWWWWWWWWW", "WWWWWWWWWW"],
          left_edge="WWW",
          right_edge="WWW",
          expected_blocked={"running_jump_R", "standing_jump_R"},
          expected_allowed=set(),
      ),
      dict(
          testcase_name="3_tile_edge_gap_extended_by_pit_neighbor_masks_running_jump",
          row=0,
          col=5,
          grid=["___.....WW", "W........W", "WWWWWWWWWW"],
          left_edge="_WW",
          right_edge="WWW",
          expected_blocked={"running_jump_L", "standing_jump_L"},
          expected_allowed=set(),
      ),
      dict(
          testcase_name="2_tile_gap_right_masks_only_standing_jump",
          row=1,
          col=3,
          grid=["WWWWWWWWWW", "W....__..W", "WWWWWWWWWW"],
          left_edge="WWW",
          right_edge="WWW",
          expected_blocked={"standing_jump_R"},
          expected_allowed={"running_jump_R"},
      ),
      dict(
          testcase_name="1_tile_gap_allows_both_jumps",
          row=1,
          col=3,
          grid=["WWWWWWWWWW", "W....s...W", "WWWWWWWWWW"],
          left_edge="WWW",
          right_edge="WWW",
          expected_blocked=set(),
          expected_allowed={"standing_jump_R", "running_jump_R"},
      ),
  )
  def test_structural_blocked_actions_masks_impossible_chasm_jumps(
      self,
      row: int,
      col: int,
      grid: list[str],
      left_edge: str,
      right_edge: str,
      expected_blocked: set[str],
      expected_allowed: set[str],
  ) -> None:
    state = _room_state(room=8, grid=grid)
    state["kid"] = {"row": row, "col": col}
    state["left_edge_col"] = left_edge
    state["right_edge_col"] = right_edge
    blocked = structural_blocked_actions(state)
    for act in expected_blocked:
      self.assertIn(act, blocked)
    for act in expected_allowed:
      self.assertNotIn(act, blocked)

  def test_solid_ceiling_suppresses_phantom_up_and_open_ceiling_exposes_up(self) -> None:
    fow = FogOfWarMap()
    fow.observe(
        _room_state(
            room=6,
            links={"left": 8, "right": 2, "up": 5, "down": 0},
            grid=["..........", "W........W", "WWWWWWWWWW"],
            above_bottom_row="WWT+.LPDWW",
        )
    )
    rm6 = fow.get_room(6)
    self.assertIsNotNone(rm6)
    assert rm6 is not None
    self.assertEqual(rm6["above_bottom_row"], "WWT+.LPDWW")
    self.assertNotIn("up", fow.unexplored_neighbors(6))
    summary6 = fow.frontier_summary(current_room=6, have_sword=0)
    self.assertIn("up->5(BLOCKED)", summary6)
    self.assertNotIn("up->5(NEW)", summary6)

    fow.observe(
        _room_state(
            room=7,
            links={"left": 0, "right": 0, "up": 3, "down": 0},
            grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"],
            above_bottom_row="WWWW._WWWW",
        )
    )
    self.assertEqual(fow.unexplored_neighbors(7), ["up"])
    self.assertIn("up->3(NEW)", fow.frontier_summary(current_room=7, have_sword=0))
    fow.mark_exit_blocked(7, 0, "up")
    self.assertEqual(fow.unexplored_neighbors(7), [])

  def test_solid_row2_suppresses_phantom_down_and_open_or_loose_row2_exposes_down(self) -> None:
    fow = FogOfWarMap()
    fow.observe(
        _room_state(
            room=5,
            links={"left": 0, "right": 1, "up": 0, "down": 6},
            grid=["..........", "..........", "WWT+.PPDWW"],
        )
    )
    self.assertNotIn("down", fow.unexplored_neighbors(5))
    self.assertIn("down->6(BLOCKED)", fow.frontier_summary(current_room=5, have_sword=0))

    fow.observe(
        _room_state(
            room=1,
            links={"left": 0, "right": 0, "up": 0, "down": 2},
            grid=["..........", "..........", "WW..L...WW"],
        )
    )
    self.assertEqual(fow.unexplored_neighbors(1), ["down"])
    fow.mark_exit_blocked(1, 2, "down")
    self.assertEqual(fow.unexplored_neighbors(1), [])

  def test_find_climbable_ledges_detects_ceiling_opening_at_row0(self) -> None:
    open_ceiling = {
        "kid": {"row": 0, "col": 5},
        "grid": ["..........", "WWWWWWWWWW", "WWWWWWWWWW"],
        "above_bottom_row": "WWWW._WWWW",
        "room_links": {"left": 0, "right": 0, "up": 5, "down": 0},
    }
    ledges = find_climbable_ledges(open_ceiling)
    self.assertIn("(above_r2 c=4 -> climb_ledge_L from c=5)", ledges)
    blocked = structural_blocked_actions(open_ceiling)
    self.assertNotIn("climb_ledge_L", blocked)
    self.assertIn("climb_ledge_R", blocked)

    solid_ceiling = {**open_ceiling, "above_bottom_row": "WWT+.LPDWW"}
    self.assertEqual(find_climbable_ledges(solid_ceiling), [])
    blocked_solid = structural_blocked_actions(solid_ceiling)
    self.assertIn("climb_ledge_L", blocked_solid)
    self.assertIn("climb_ledge_R", blocked_solid)

  def test_pit_has_spikes_below_and_masks_safe_hang_drop(self) -> None:
    # Pit at col 3 on row 0 drops to spikes at row 2; pit at col 7 on row 0 has safe floor at row 1.
    state_r0 = _room_state(
        room=6,
        grid=["W.._..._..", "W.._......", "W..s...s.."],
    )
    state_r0["kid"] = {"row": 0, "col": 5}
    self.assertTrue(pit_has_spikes_below(state_r0, 3))
    self.assertFalse(pit_has_spikes_below(state_r0, 7))
    blocked_r0 = structural_blocked_actions(state_r0)
    self.assertIn("safe_hang_drop_L", blocked_r0)
    self.assertNotIn("safe_hang_drop_R", blocked_r0)

    # Pit on row 1 with spikes in below_top_row at col 6 on the right.
    state_r1_below = _room_state(
        room=4,
        grid=["WWWWWWWWWW", "W._..._..W", "W._..._..W"],
        below_top_row="......s...",
    )
    state_r1_below["kid"] = {"row": 1, "col": 4}
    self.assertFalse(pit_has_spikes_below(state_r1_below, 2))
    self.assertTrue(pit_has_spikes_below(state_r1_below, 6))
    blocked_r1 = structural_blocked_actions(state_r1_below)
    self.assertNotIn("safe_hang_drop_L", blocked_r1)
    self.assertIn("safe_hang_drop_R", blocked_r1)

  def test_clear_all_exit_blocks_clears_all_rooms(self) -> None:
    fow = FogOfWarMap()
    fow.observe(_room_state(room=1, links={"left": 5, "right": 2, "up": 0, "down": 0}))
    fow.observe(_room_state(room=2, links={"left": 1, "right": 3, "up": 0, "down": 0}))
    fow.mark_exit_blocked(1, 1, "left")
    fow.mark_exit_blocked(2, 1, "right")
    self.assertEqual(fow.unexplored_neighbors(1), [])
    self.assertEqual(fow.unexplored_neighbors(2), [])
    fow.clear_all_exit_blocks()
    self.assertEqual(fow.unexplored_neighbors(1), ["left"])
    self.assertEqual(fow.unexplored_neighbors(2), ["right"])

  def test_pressed_buttons_and_reset_dynamic_state(self) -> None:
    fow = FogOfWarMap()
    fow.observe(
        _room_state(
            room=8,
            links={"left": 7, "right": 9, "up": 0, "down": 0},
            grid=["__________", "..._...B..", "WWWWWWWWWW"],
        )
    )
    fow.observe(
        _room_state(
            room=2,
            links={"left": 1, "right": 3, "up": 0, "down": 0},
            guard={"room": 2, "col": 5, "row": 1, "alive": True},
        )
    )
    fow.record_button_pressed(8, 1, 7)
    fow.mark_exit_blocked(8, 0, "left")
    fow.record_fatal_action(8, 2, "safe_hang_drop_R")

    self.assertTrue(fow.is_button_pressed(8, 1, 7))
    self.assertFalse(fow.is_button_pressed(8, 1, 2))
    self.assertEqual(fow.pressed_buttons, {(8, 1, 7)})

    fow.reset_dynamic_state()
    self.assertFalse(fow.is_button_pressed(8, 1, 7))
    self.assertEqual(fow.pressed_buttons, set())
    self.assertEqual(fow.unexplored_neighbors(8), ["left", "right"])
    self.assertEqual(fow.fatal_actions_for(8, 2), {"safe_hang_drop_R"})
    self.assertEqual(fow.guard_rooms, [2])

  def test_structural_blocked_actions_masks_pressed_button_unless_closed_gate_visible(self) -> None:
    state_open = _room_state(
        room=8,
        links={"left": 7, "right": 9, "up": 0, "down": 0},
        grid=["__________", "..._...B..", "WWWWWWWWWW"],
    )
    state_open["kid"] = {"row": 1, "col": 6}
    state_open["left_edge_col"] = "OWW"
    state_open["right_edge_col"] = "WWW"

    # Unpressed -> press_button is allowed.
    self.assertNotIn("press_button", structural_blocked_actions(state_open, pressed_buttons=set()))
    # Already pressed & no closed gate 'G' -> press_button is masked.
    self.assertIn("press_button", structural_blocked_actions(state_open, pressed_buttons={(8, 1, 7)}))

    # Closed border gate 'G' visible -> re-pressing allowed even if in pressed_buttons.
    state_closed_border = {**state_open, "left_edge_col": "GWW"}
    self.assertNotIn(
        "press_button",
        structural_blocked_actions(state_closed_border, pressed_buttons={(8, 1, 7)}),
    )

    # Closed in-room gate 'G' visible -> re-pressing allowed even if in pressed_buttons.
    state_closed_room = {**state_open, "grid": ["G_________", "..._...B..", "WWWWWWWWWW"]}
    self.assertNotIn(
        "press_button",
        structural_blocked_actions(state_closed_room, pressed_buttons={(8, 1, 7)}),
    )

  def test_noop_buttons_stay_blocked_even_with_closed_gate_and_clear_on_reset(self) -> None:
    fow = FogOfWarMap()
    fow.record_button_pressed(8, 0, 6, opened_gate=False)
    fow.record_button_pressed(8, 1, 7, opened_gate=True)
    self.assertEqual(fow.pressed_buttons, {(8, 0, 6), (8, 1, 7)})
    self.assertEqual(fow.noop_buttons, {(8, 0, 6)})

    state_r0_closed = _room_state(
        room=8,
        links={"left": 7, "right": 9, "up": 0, "down": 0},
        grid=["......B...", "..._...B..", "WWWWWWWWWW"],
    )
    state_r0_closed["kid"] = {"row": 0, "col": 5}
    state_r0_closed["left_edge_col"] = "GWW"
    # Even though left_edge_col has closed gate 'G', (8, 0, 6) is a noop_button -> still blocked.
    self.assertIn(
        "press_button",
        structural_blocked_actions(
            state_r0_closed,
            pressed_buttons=fow.pressed_buttons,
            noop_buttons=fow.noop_buttons,
        ),
    )

    # Timed gate button (8, 1, 7) is NOT in noop_buttons -> re-enabled by closed gate 'G'.
    state_r1_closed = {**state_r0_closed, "kid": {"row": 1, "col": 6}}
    self.assertNotIn(
        "press_button",
        structural_blocked_actions(
            state_r1_closed,
            pressed_buttons=fow.pressed_buttons,
            noop_buttons=fow.noop_buttons,
        ),
    )

    fow.reset_dynamic_state()
    self.assertEqual(fow.noop_buttons, set())
    self.assertEqual(fow.pressed_buttons, set())

  def test_recommended_exit_dir_frontier_sword_and_exit_door(self) -> None:
    fow = FogOfWarMap()
    # Room 1 has only down -> 2 open (left/right walls).
    fow.observe(
        _room_state(
            room=1,
            links={"left": 5, "right": 0, "up": 0, "down": 2},
            grid=["W........W", "W........W", "W..._....W"],
        )
    )
    self.assertEqual(fow.recommended_exit_dir(1, have_sword=0), "DOWN")

    # Visit Room 2 (has sword in Room 4 via left from Room 2, and unvisited right -> 3).
    fow.observe(
        _room_state(
            room=2,
            links={"left": 4, "right": 3, "up": 1, "down": 0},
            grid=["..........", "..........", "WWWWWWWWWW"],
            above_bottom_row="_____.____",
        )
    )
    # From Room 1, nearest unexplored frontier is via DOWN to Room 2.
    self.assertEqual(fow.recommended_exit_dir(1, have_sword=0), "DOWN")
    # From Room 2, nearest unexplored frontier is LEFT (first in _DIR_KEYS).
    self.assertEqual(fow.recommended_exit_dir(2, have_sword=0), "LEFT")

    # Visit Room 3 (no sword, no exits) and Room 4 (has Sword 'S').
    fow.observe(
        _room_state(
            room=3,
            links={"left": 2, "right": 0, "up": 0, "down": 0},
            grid=["..........", "..........", "WWWWWWWWWW"],
        )
    )
    fow.observe(
        _room_state(
            room=4,
            links={"left": 0, "right": 2, "up": 0, "down": 0},
            grid=["..........", "...S......", "WWWWWWWWWW"],
        )
    )
    # Unarmed -> recommends direction toward known Sword@rm4.
    self.assertEqual(fow.recommended_exit_dir(1, have_sword=0), "DOWN")
    self.assertEqual(fow.recommended_exit_dir(2, have_sword=0), "LEFT")
    # Already inside Sword room -> empty string.
    self.assertEqual(fow.recommended_exit_dir(4, have_sword=0), "")

    # Observe open Exit Door in Room 1; armed -> recommends going back to Room 1.
    fow.observe(
        _room_state(
            room=1,
            links={"left": 5, "right": 0, "up": 0, "down": 2},
            grid=["W........W", "W...E....W", "W..._....W"],
            gates=[{"type": "exit_door", "row": 1, "col": 4, "is_open": True}],
        )
    )
    self.assertEqual(fow.recommended_exit_dir(4, have_sword=1), "RIGHT")
    self.assertEqual(fow.recommended_exit_dir(2, have_sword=1), "UP")
    self.assertEqual(fow.recommended_exit_dir(1, have_sword=1), "")

  def test_open_exit_rows_excludes_closed_border_gates_and_walls_and_opens_on_o(self) -> None:
    fow = FogOfWarMap()
    # Room 1: row 0 reaches left, row 2 has pit down, but left_edge_col='GWW' closes all left rows.
    s_rm1 = _room_state(
        room=1,
        links={"left": 5, "right": 0, "up": 0, "down": 2},
        grid=["..._......", "W........W", "W..._....W"],
    )
    s_rm1["left_edge_col"] = "GWW"
    fow.observe(s_rm1)
    self.assertEqual(fow._open_exit_rows(1, "left"), [])
    self.assertEqual(fow.unexplored_neighbors(1), ["down"])
    self.assertEqual(fow.recommended_exit_dir(1, have_sword=0), "DOWN")

    # Room 8: left_edge_col='GWW' suppresses left(r0); opening gate ('OWW') immediately opens left(r0).
    s_rm8_closed = _room_state(
        room=8,
        links={"left": 7, "right": 9, "up": 0, "down": 0},
        grid=["___.......", "..._...B..", "WWWWWWWWWW"],
    )
    s_rm8_closed["left_edge_col"] = "GWW"
    s_rm8_closed["right_edge_col"] = "GWW"
    fow.observe(s_rm8_closed)
    self.assertEqual(fow._open_exit_rows(8, "left"), [])
    self.assertEqual(fow._open_exit_rows(8, "right"), [])
    self.assertEqual(fow.unexplored_neighbors(8), [])

    s_rm8_open = {**s_rm8_closed, "left_edge_col": "OWW", "right_edge_col": "WOG"}
    fow.observe(s_rm8_open)
    self.assertEqual(fow._open_exit_rows(8, "left"), [0])
    self.assertEqual(fow._open_exit_rows(8, "right"), [1])
    self.assertEqual(fow.unexplored_neighbors(8), ["left", "right"])

  def test_structural_blocked_actions_masks_blind_border_pit_walk_and_jump(self) -> None:
    s_left = _room_state(
        room=12,
        links={"left": 11, "right": 0, "up": 0, "down": 0},
        grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"],
    )
    s_left["kid"] = {"row": 0, "col": 0}
    s_left["left_edge_col"] = "_WW"
    blocked_left = structural_blocked_actions(s_left)
    self.assertTrue({"walk_left", "running_jump_L", "standing_jump_L"}.issubset(blocked_left))

    s_right = _room_state(
        room=12,
        links={"left": 0, "right": 13, "up": 0, "down": 0},
        grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"],
    )
    s_right["kid"] = {"row": 0, "col": 9}
    s_right["right_edge_col"] = "sWW"
    blocked_right = structural_blocked_actions(s_right)
    self.assertTrue({"walk_right", "running_jump_R", "standing_jump_R"}.issubset(blocked_right))

  def test_structural_blocked_actions_masks_climb_ledge_at_open_horizontal_doorway(self) -> None:
    # At col=0 with open left doorway on row=1 and target_exit_dir="LEFT", mask climb_ledge_L.
    s_open_left = _room_state(
        room=20,
        links={"left": 12, "right": 0, "up": 0, "down": 0},
        grid=["_.........", "..........", "WWWWWWWWWW"],
    )
    s_open_left["kid"] = {"row": 1, "col": 0}
    s_open_left["left_edge_col"] = ".OW"
    self.assertIn(
        "climb_ledge_L",
        structural_blocked_actions(s_open_left, target_exit_dir="LEFT"),
    )
    # Without target_exit_dir="LEFT", climb_ledge_L stays allowed.
    self.assertNotIn(
        "climb_ledge_L",
        structural_blocked_actions(s_open_left, target_exit_dir="UP"),
    )
    # Unarmed guard room in left link must NOT trigger open-doorway mask.
    self.assertIn(
        "walk_left",
        structural_blocked_actions(s_open_left, guard_rooms=[12], target_exit_dir="LEFT"),
    )
    # Closed gate on left_edge_col does NOT count as open doorway (unmasked unless no other ledge).
    s_closed_left = {**s_open_left, "left_edge_col": ".GW"}
    self.assertNotIn(
        "climb_ledge_L",
        structural_blocked_actions(s_closed_left, target_exit_dir="LEFT"),
    )

    # Mirror for col=9, target_exit_dir="RIGHT", and climb_ledge_R.
    s_open_right = _room_state(
        room=12,
        links={"left": 0, "right": 20, "up": 0, "down": 0},
        grid=["........._", "..........", "WWWWWWWWWW"],
    )
    s_open_right["kid"] = {"row": 1, "col": 9}
    s_open_right["right_edge_col"] = "..W"
    self.assertIn(
        "climb_ledge_R",
        structural_blocked_actions(s_open_right, target_exit_dir="RIGHT"),
    )
    self.assertNotIn(
        "climb_ledge_R",
        structural_blocked_actions(s_open_right, target_exit_dir="LEFT"),
    )


if __name__ == "__main__":
  absltest.main()
