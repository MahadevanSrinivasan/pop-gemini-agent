"""Deterministic offline unit tests for pop_agent.decisions_policy."""

from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from pop_agent.decisions_policy import ACTION_OPTIONS
from pop_agent.decisions_policy import DecisionsPolicy
from pop_agent.decisions_policy import execute_action
from pop_agent.decisions_policy import run_decisions_loop
from pop_agent.recorder import BackgroundFrameRecorder
from pop_agent.recorder import render_webm
from pop_agent.strategist import ExploredMap
from pop_agent.strategist import StrategistPlanner
from pop_agent.strategist import is_noop_step


def _sample_state(
    level: int = 1,
    room: int = 1,
    col: int = 4,
    row: int = 2,
    alive: bool = True,
    have_sword: int = 0,
    grid: list[str] | None = None,
    gates: list[dict[str, object]] | None = None,
) -> dict[str, object]:
  """Builds a deterministic SDLPoP /state payload for tests."""
  default_grid = ["W_________", "..........", "W........W"]
  return {
      "ok": True,
      "level": level,
      "drawn_room": room,
      "have_sword": have_sword,
      "hitp_curr": 3,
      "guardhp_curr": 0,
      "kid": {
          "room": room,
          "col": col,
          "row": row,
          "x": 58 + col * 14,
          "y": 181,
          "dir": "R",
          "alive": alive,
          "sword": 0,
      },
      "guard": {"room": 0, "col": 0, "row": 0, "x": 0, "hp": 0, "alive": False},
      "room_links": {"left": 2, "right": 3, "up": 0, "down": 4},
      "below_top_row": "..........",
      "grid": grid or default_grid,
      "grid_overlay": grid or default_grid,
      "gates": gates or [],
  }


class DecisionsPolicyTest(parameterized.TestCase):
  """Tests for DecisionsPolicy, execute_action, and run_decisions_loop."""

  def test_action_options_contains_expected_16_actions(self) -> None:
    self.assertEqual(len(ACTION_OPTIONS), 16)
    for required in (
        "standing_jump_L",
        "standing_jump_R",
        "press_button",
        "pickup_sword",
        "fight_guard",
        "enter_exit_door",
    ):
      self.assertIn(required, ACTION_OPTIONS)

  def test_execute_pickup_sword_walks_to_sword_and_picks_up(self) -> None:
    bridge = mock.MagicMock()
    state = _sample_state(col=5, row=2, grid=["W_________", "..........", "W.S......W"])
    status = execute_action(bridge, "pickup_sword", state)
    self.assertEqual(status, "picked_up_sword_col_2")
    bridge.send_skill.assert_called_once_with("walk_to", col=2)
    bridge.send_macro.assert_called_once_with("pickup")

  def test_decide_parses_choice_answer_and_includes_buttons_and_doors(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={
            "action": SimpleNamespace(
                choice="walk_right",
                confidence=0.92,
                probabilities={"walk_right": 0.92, "walk_left": 0.08},
            )
        }
    )
    policy = DecisionsPolicy(client=mock_client, model="gemini-decision-1")
    state = _sample_state(
        room=9,
        col=2,
        row=1,
        have_sword=1,
        grid=["B________W", "P.TEET...W", "WWWWWWWWWW"],
        gates=[
            {"col": 3, "row": 1, "tile_id": 16, "type": "exit_door", "is_open": False},
            {"col": 4, "row": 1, "tile_id": 17, "type": "exit_door", "is_open": False},
        ],
    )
    history = [(9, 2, 1, "walk_right", "timeout:timeout")]

    action, conf, lat_ms, probs = policy.decide(state, {9}, history)

    self.assertEqual(action, "walk_right")
    self.assertAlmostEqual(conf, 0.92)
    self.assertGreaterEqual(lat_ms, 0.0)
    self.assertEqual(probs, {"walk_right": 0.92, "walk_left": 0.08})

    call_kwargs = mock_client.decisions.create.call_args.kwargs
    self.assertEqual(call_kwargs["model"], "gemini-decision-1")
    self.assertIn("room=9", call_kwargs["input"])
    self.assertIn("buttons: (r=0 c=0)", call_kwargs["input"])
    self.assertIn("exit_doors: (c=3 r=1 open=False)", call_kwargs["input"])
    self.assertEqual(
        set(call_kwargs["questions"]["action"]["criteria"].keys()),
        set(ACTION_OPTIONS) - {
            "press_button",
            "pickup_sword",
            "enter_exit_door",
            "climb_ledge_R",
            "safe_hang_drop_L",
            "safe_hang_drop_R",
        },
    )

  def test_decide_anti_oscillation_masks_walk_actions_after_4_repeats(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={
            "action": SimpleNamespace(
                choice="climb_ledge_L",
                confidence=0.71,
                probabilities={"climb_ledge_L": 0.71, "enter_exit_door": 0.29},
            )
        }
    )
    policy = DecisionsPolicy(client=mock_client)
    state = _sample_state(room=9, col=2, row=1, grid=["._________", "..........", "W........W"])
    history = [
        (9, 1, 1, "walk_right", "timeout:timeout"),
        (9, 8, 1, "walk_left", "timeout:timeout"),
        (9, 2, 1, "walk_right", "timeout:timeout"),
        (9, 8, 1, "walk_left", "timeout:timeout"),
    ]

    action, conf, _, _ = policy.decide(state, {9}, history)
    self.assertEqual(action, "climb_ledge_L")
    self.assertAlmostEqual(conf, 0.71)
    criteria = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("walk_left", criteria)
    self.assertNotIn("walk_right", criteria)
    self.assertIn("climb_ledge_L", criteria)

  def test_decide_masks_fight_guard_and_notes_unarmed_when_no_sword(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={
            "action": SimpleNamespace(
                choice="fight_guard",
                confidence=0.60,
                probabilities={"fight_guard": 0.60, "pickup_sword": 0.40},
            )
        }
    )
    policy = DecisionsPolicy(client=mock_client)
    state = _sample_state(room=4, col=5, row=1, have_sword=0, grid=["__________", "W.S.......", "WWWWWWWWWW"])

    action, conf, _, _ = policy.decide(state, {1, 4}, [])
    self.assertEqual(action, "pickup_sword")
    self.assertAlmostEqual(conf, 0.40)
    call_kwargs = mock_client.decisions.create.call_args.kwargs
    self.assertIn("UNARMED: must find and pick up sword (S) before fighting guards!", call_kwargs["input"])
    self.assertNotIn("fight_guard", call_kwargs["questions"]["action"]["criteria"])

  @parameterized.named_parameters(
      dict(testcase_name="step_edge_l", action="step_to_edge_L", skill="step_to_edge", kw={"dir": "L"}),
      dict(testcase_name="climb_r", action="climb_ledge_R", skill="climb_ledge", kw={"dir": "R"}),
      dict(testcase_name="jump_l", action="running_jump_L", skill="running_jump", kw={"dir": "L"}),
      dict(testcase_name="hang_r", action="safe_hang_drop_R", skill="safe_hang_drop", kw={"dir": "R"}),
      dict(testcase_name="fight", action="fight_guard", skill="fight_guard", kw={"max_sec": 10.0}),
  )
  def test_execute_action_dispatches_skills(
      self, action: str, skill: str, kw: dict[str, object]
  ) -> None:
    bridge = mock.MagicMock()
    bridge.send_skill.return_value = {"status": "ok", "reason": "done"}
    status = execute_action(bridge, action, _sample_state())
    self.assertEqual(status, "ok:done")
    bridge.send_skill.assert_called_once_with(skill, **kw)

  def test_execute_walk_picks_up_sword_on_path(self) -> None:
    bridge = mock.MagicMock()
    state = _sample_state(col=5, row=2, grid=["W_________", "..........", "W.S......W"])
    status = execute_action(bridge, "walk_left", state)
    self.assertEqual(status, "pickup_col_2")
    bridge.send_skill.assert_called_once_with("walk_to", col=2)
    bridge.send_macro.assert_called_once_with("pickup")

  def test_execute_walk_crosses_room_near_boundary_via_walk_to(self) -> None:
    bridge = mock.MagicMock()
    bridge.send_skill.return_value = {"status": "reached", "reason": "room_changed"}
    self.assertEqual(execute_action(bridge, "walk_left", _sample_state(col=1, row=1)), "reached:room_changed")
    bridge.send_skill.assert_called_with("walk_to", col=-1)

    self.assertEqual(execute_action(bridge, "walk_right", _sample_state(col=8, row=1)), "reached:room_changed")
    bridge.send_skill.assert_called_with("walk_to", col=10)

    bridge.send_skill.return_value = {"status": "reached", "reason": "reached"}
    self.assertEqual(execute_action(bridge, "walk_left", _sample_state(col=4, row=1)), "reached:reached")
    bridge.send_skill.assert_called_with("walk_to", col=0)

  @mock.patch("pop_agent.decisions_policy.time.sleep")
  def test_execute_enter_exit_door_walks_to_tile16_and_sends_up_space(
      self, mock_sleep: mock.MagicMock
  ) -> None:
    bridge = mock.MagicMock()
    state = _sample_state(
        col=1,
        row=1,
        gates=[
            {"type": "exit_door", "col": 3, "row": 1, "tile_id": 16, "is_open": True},
            {"type": "exit_door", "col": 4, "row": 1, "tile_id": 17, "is_open": True},
        ],
    )
    status = execute_action(bridge, "enter_exit_door", state)
    self.assertEqual(status, "entered_exit_door")
    bridge.send_skill.assert_called_once_with("walk_to", col=3)
    self.assertEqual(bridge.send_events.call_count, 2)
    self.assertEqual(bridge.send_events.call_args_list[0].args[0][0]["key"], "UP")
    self.assertEqual(bridge.send_events.call_args_list[1].args[0][0]["key"], "SPACE")
    self.assertEqual(mock_sleep.call_count, 2)

  @mock.patch("pop_agent.recorder.PiBridgeClient")
  @mock.patch("pop_agent.decisions_policy.time.sleep")
  def test_run_decisions_loop_handles_death_guard_and_clear(
      self, mock_sleep: mock.MagicMock, mock_client_cls: mock.MagicMock
  ) -> None:
    def _fake_capture(out_path: Path) -> Path:
      Path(out_path).write_bytes(b"png")
      return Path(out_path)

    mock_client_cls.return_value.capture_frame.side_effect = _fake_capture
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(
            answers={"action": {"choice": "fight_guard", "confidence": 0.95, "probabilities": {"fight_guard": 0.95}}}
        ),
        SimpleNamespace(
            answers={"action": {"choice": "enter_exit_door", "confidence": 0.99, "probabilities": {"enter_exit_door": 0.99}}}
        ),
    ]
    policy = DecisionsPolicy(client=mock_client)

    bridge = mock.MagicMock()
    bridge.base_url = "http://192.0.2.1:8765"
    bridge.get_state.side_effect = [
        _sample_state(level=1, room=1, have_sword=0),  # initial
        _sample_state(level=1, room=1, alive=False, have_sword=0),  # turn 1: dead -> restart
        _sample_state(level=1, room=1, alive=True, have_sword=1),  # turn 2: fight
        _sample_state(level=1, room=2, have_sword=1),  # post turn 2
        _sample_state(
            level=1,
            room=2,
            col=7,
            row=1,
            have_sword=1,
            gates=[{"type": "exit_door", "col": 7, "row": 1, "tile_id": 16, "is_open": True}],
        ),  # turn 3: exit
        _sample_state(level=2, room=5, have_sword=1),  # post turn 3: level cleared!
    ]
    bridge.send_skill.return_value = {"status": "ok", "reason": "guard_defeated"}

    with tempfile.TemporaryDirectory() as tmpdir:
      summary = run_decisions_loop(bridge, policy, max_turns=10, record_dir=Path(tmpdir))

    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["have_sword_start"], 0)
    self.assertEqual(summary["have_sword_end"], 1)
    self.assertEqual(summary["deaths"], 1)
    self.assertEqual(summary["guards_defeated"], 1)
    self.assertEqual(summary["visited_rooms"], [1, 2])
    self.assertEqual(summary["turns"], 3)
    self.assertGreaterEqual(summary["frames_saved"], 1)
    bridge.send_macro.assert_any_call("restart_level")
    self.assertEqual(bridge.send_events.call_count, 2)
    self.assertGreaterEqual(mock_sleep.call_count, 4)

  def test_background_frame_recorder_saves_sequential_frames_and_recovers_errors(self) -> None:
    captured = threading.Event()
    calls = 0

    def _capture_side_effect(out_path: Path) -> Path:
      nonlocal calls
      calls += 1
      if calls == 2:
        raise RuntimeError("transient frame error")
      Path(out_path).write_bytes(b"fake-png")
      if calls >= 4:
        captured.set()
      return Path(out_path)

    mock_bridge_client = mock.MagicMock()
    mock_bridge_client.capture_frame.side_effect = _capture_side_effect

    with tempfile.TemporaryDirectory() as tmpdir:
      rec = BackgroundFrameRecorder(
          "http://192.0.2.1:8765", tmpdir, interval_s=0.01, client=mock_bridge_client
      )
      with rec:
        self.assertTrue(captured.wait(timeout=2.0))
      saved = rec.frames_saved
      self.assertGreaterEqual(saved, 3)
      files = sorted(p.name for p in Path(tmpdir).glob("frame_*.png"))
      self.assertEqual(files, [f"frame_{i:04d}.png" for i in range(saved)])

  def test_render_webm_raises_when_no_frames(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      with self.assertRaises(FileNotFoundError):
        render_webm(tmpdir, Path(tmpdir) / "out.webm")

  def test_hybrid_strategist_replan_triggers_and_feeds_subgoal(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(text="Explore left to find the sword."),
        SimpleNamespace(text="Sword found, head right to fight guard."),
    ]
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.88, "probabilities": {"walk_left": 0.88}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.85, "probabilities": {"walk_left": 0.85}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.91, "probabilities": {"walk_right": 0.91}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    planner = StrategistPlanner(client=mock_client)

    bridge = mock.MagicMock()
    bridge.base_url = "http://192.0.2.1:8765"
    bridge.get_state.side_effect = [
        _sample_state(level=1, room=1, have_sword=0),  # initial
        _sample_state(level=1, room=1, col=4, row=2, have_sword=0),  # turn 1 -> replan (first)
        _sample_state(level=1, room=1, col=2, row=2, have_sword=0),  # post turn 1
        _sample_state(level=1, room=1, col=2, row=2, have_sword=0),  # turn 2 -> NO replan (same room, not stuck)
        _sample_state(level=1, room=2, col=8, row=1, have_sword=1),  # post turn 2
        _sample_state(level=1, room=2, col=8, row=1, have_sword=1),  # turn 3 -> replan (room+sword change)
        _sample_state(level=2, room=5, have_sword=1),  # post turn 3 -> cleared
    ]
    bridge.send_skill.return_value = {"status": "ok", "reason": "reached"}

    summary = run_decisions_loop(bridge, policy, max_turns=5, planner=planner)

    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["planner_model"], "gemini-3.1-flash-lite")
    self.assertEqual(summary["planner_calls"], 2)
    self.assertEqual(mock_client.models.generate_content.call_count, 2)
    first_dec_input = mock_client.decisions.create.call_args_list[0].kwargs["input"]
    self.assertIn("strategist_subgoal: Explore left to find the sword.", first_dec_input)
    third_dec_input = mock_client.decisions.create.call_args_list[2].kwargs["input"]
    self.assertIn("strategist_subgoal: Sword found, head right to fight guard.", third_dec_input)

  def test_explored_map_tracks_guard_and_unarmed_deaths(self) -> None:
    emap = ExploredMap()
    s1 = _sample_state(room=2, have_sword=0)
    emap.update(s1, died=False)
    s3 = _sample_state(room=3, have_sword=0)
    s3["guard"] = {"room": 3, "col": 5, "row": 1, "x": 120, "hp": 3, "alive": True}
    emap.update(s3, died=True)
    text = emap.format_summary(s1, [(3, 0, 1, "walk_right", "stopped:died")])
    self.assertIn("rm3:", text)
    self.assertIn("GUARD_ALIVE@(1, 5)", text)
    self.assertIn("deaths=1(unarmed=1)", text)

  def test_strategist_falls_back_on_429_or_503(self) -> None:
    from google.genai import errors

    mock_client = mock.MagicMock()
    err_429 = errors.APIError(429, {"error": {"code": 429, "message": "quota"}}, None)
    mock_client.models.generate_content.side_effect = [
        err_429,
        SimpleNamespace(text="Fallback subgoal: explore left."),
    ]
    planner = StrategistPlanner(client=mock_client)
    emap = ExploredMap()
    state = _sample_state(room=1, have_sword=0)
    emap.update(state)

    subgoal, _ = planner.plan(state, emap, [])
    self.assertEqual(subgoal, "Fallback subgoal: explore left.")
    self.assertEqual(planner.model, "gemini-3.5-flash")
    self.assertEqual(mock_client.models.generate_content.call_count, 2)

  def test_strategist_falls_back_to_fog_of_war_hint_when_all_models_fail(self) -> None:
    from google.genai import errors

    mock_client = mock.MagicMock()
    err_503 = errors.APIError(503, {"error": {"code": 503, "message": "unavailable"}}, None)
    mock_client.models.generate_content.side_effect = err_503
    planner = StrategistPlanner(client=mock_client)
    emap = ExploredMap()
    state = _sample_state(room=1, have_sword=0)
    emap.update(state)

    subgoal, lat = planner.plan(
        state, emap, [],
        frontier_summary="fog_of_war: current_rm=1\nfrontier_exits: here@rm1: left->2\nknown_targets: Sword(S)@rm6: go left",
    )
    self.assertEqual(lat, 0.0)
    self.assertEqual(mock_client.models.generate_content.call_count, 3)
    self.assertIn("Sword(S)@rm6", subgoal)
    self.assertIn("left->2", subgoal)

  def test_unarmed_guard_flee_skips_api_when_single_criterion_and_flees_opposite_direction(self) -> None:
    mock_client = mock.MagicMock()
    policy = DecisionsPolicy(client=mock_client)
    state = _sample_state(room=3, col=1, row=1, have_sword=0)
    state["kid"]["x"] = 75
    state["guard"] = {"room": 3, "col": 5, "row": 1, "x": 140, "hp": 3, "alive": True}

    action, conf, lat_ms, probs = policy.decide(state, {1, 2, 3}, [], guard_rooms=[3])
    self.assertEqual(action, "walk_left")
    self.assertAlmostEqual(conf, 1.0)
    self.assertAlmostEqual(lat_ms, 0.0)
    self.assertEqual(probs, {"walk_left": 1.0})
    mock_client.decisions.create.assert_not_called()
    formatted = policy.format_state(state, {1, 2, 3}, [], guard_rooms=[3])
    self.assertIn("Room 3 has an armed guard", formatted)

    state["guard"]["x"] = 40
    action2, conf2, lat_ms2, _ = policy.decide(state, {1, 2, 3}, [], guard_rooms=[3])
    self.assertEqual(action2, "walk_right")
    self.assertAlmostEqual(conf2, 1.0)
    self.assertAlmostEqual(lat_ms2, 0.0)
    mock_client.decisions.create.assert_not_called()

  def test_decide_single_remaining_option_returns_without_api_call(self) -> None:
    mock_client = mock.MagicMock()
    policy = DecisionsPolicy(client=mock_client)
    state = _sample_state(room=1, have_sword=0)
    blocked = set(ACTION_OPTIONS) - {"standing_jump_R", "fight_guard"}
    action, conf, lat_ms, probs = policy.decide(state, {1}, [], extra_blocked=blocked)
    self.assertEqual(action, "standing_jump_R")
    self.assertAlmostEqual(conf, 1.0)
    self.assertAlmostEqual(lat_ms, 0.0)
    self.assertEqual(probs, {"standing_jump_R": 1.0})
    mock_client.decisions.create.assert_not_called()

  def test_decide_zero_remaining_options_falls_back_to_non_lethal(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={"action": {"choice": "walk_left", "confidence": 0.8, "probabilities": {"walk_left": 0.8}}}
    )
    policy = DecisionsPolicy(client=mock_client)
    state = _sample_state(room=1, have_sword=0)
    action, _, _, _ = policy.decide(state, {1}, [], extra_blocked=set(ACTION_OPTIONS))
    self.assertEqual(action, "walk_left")
    criteria = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertGreaterEqual(len(criteria), 2)
    self.assertNotIn("fight_guard", criteria)

  @parameterized.named_parameters(
      dict(testcase_name="stand_jump_l", action="standing_jump_L", dir_ch="L"),
      dict(testcase_name="stand_jump_r", action="standing_jump_R", dir_ch="R"),
  )
  def test_execute_standing_jump_dispatches_skill(self, action: str, dir_ch: str) -> None:
    bridge = mock.MagicMock()
    bridge.send_skill.return_value = {"status": "ok", "reason": "jumped"}
    status = execute_action(bridge, action, _sample_state())
    self.assertEqual(status, "ok:jumped")
    bridge.send_skill.assert_called_once_with("standing_jump", dir=dir_ch)

  def test_format_state_includes_pit_width_hints(self) -> None:
    policy = DecisionsPolicy(client=mock.MagicMock())
    state_1_and_2 = _sample_state(
        room=6,
        col=4,
        row=1,
        grid=["__________", "W.s..__..W", "WWWWWWWWWW"],
    )
    text = policy.format_state(state_1_and_2, {6}, [])
    self.assertIn("pit_hints: pit_left=1_tile(use standing_jump_L) | pit_right=2+_tiles(use running_jump_R)", text)

    state_clear = _sample_state(room=1, col=4, row=1, grid=["__________", "W........W", "WWWWWWWWWW"])
    self.assertNotIn("pit_hints:", policy.format_state(state_clear, {1}, []))

    state_deep_r1 = _sample_state(
        room=8,
        col=6,
        row=1,
        grid=["WWWWWWWWWW", "W..._....W", "W..._....W"],
    )
    text_r1 = policy.format_state(state_deep_r1, {8}, [])
    self.assertIn("deep_pit_at_col=4(use safe_hang_drop to survive drop!)", text_r1)

    state_deep_r2 = _sample_state(
        room=8,
        col=2,
        row=2,
        grid=["WWWWWWWWWW", "WWWWWWWWWW", "W..._....W"],
    )
    state_deep_r2["below_top_row"] = "...._....."
    text_r2 = policy.format_state(state_deep_r2, {8}, [])
    self.assertIn("deep_pit_at_col=4(use safe_hang_drop to survive drop!)", text_r2)

    state_deep_r0 = _sample_state(
        room=8,
        col=2,
        row=0,
        grid=["W..._....W", "W..._....W", "WWWWWWWWWW"],
    )
    self.assertNotIn("deep_pit_at_col=", policy.format_state(state_deep_r0, {8}, []))

    state_deep_r0_spikes = _sample_state(
        room=6,
        col=1,
        row=0,
        grid=["W.._......", "W.._......", "W..s......"],
    )
    spike_hint_text = policy.format_state(state_deep_r0_spikes, {6}, [])
    self.assertIn(
        "SPIKE_PIT_at_col=3(LETHAL! DO NOT DROP — jump over!)",
        spike_hint_text,
    )
    self.assertNotIn("use safe_hang_drop to survive drop!", spike_hint_text)

    state_deep_r0_3row = _sample_state(
        room=8,
        col=1,
        row=0,
        grid=["W.._......", "W.._......", "W.._......"],
    )
    self.assertIn(
        "deep_pit_at_col=3(use safe_hang_drop to survive drop!)",
        policy.format_state(state_deep_r0_3row, {8}, []),
    )

  def test_run_decisions_loop_marks_exit_blocked_on_no_climbable_ledge_at_edge(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "climb_ledge_L", "confidence": 0.9, "probabilities": {"climb_ledge_L": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_edge = _sample_state(level=1, room=1, col=0, row=1, grid=["__________", "..........", "WWWWWWWWWW"])
    s_edge["left_edge_col"] = ".WW"
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_edge,
        s_edge,
        s_edge,
        s_edge,
        _sample_state(level=2, room=5),
    ]
    bridge.send_skill.side_effect = [
        {"status": "failed", "reason": "no_climbable_ledge"},
        {"status": "reached", "reason": "room_changed"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=2)
    self.assertTrue(summary["cleared"])
    turn2_prompt = mock_client.decisions.create.call_args_list[1].kwargs["input"]
    self.assertIn("left->2(BLOCKED)", turn2_prompt)

  def test_execute_press_button_walks_to_button_and_reports_absent(self) -> None:
    bridge = mock.MagicMock()
    bridge.send_skill.return_value = {"status": "ok", "reason": "reached"}
    state = _sample_state(col=5, row=1, grid=["__________", "W.B.......", "WWWWWWWWWW"])
    status = execute_action(bridge, "press_button", state)
    self.assertEqual(status, "pressed_button_col_2")
    bridge.send_skill.assert_called_once_with("walk_to", col=2)

    no_btn = execute_action(bridge, "press_button", _sample_state(col=5, row=1))
    self.assertEqual(no_btn, "no_button_on_row")

  def test_run_decisions_loop_blocks_noop_actions_across_col_bounce_until_room_or_row_changes(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "climb_ledge_L", "confidence": 0.9, "probabilities": {"climb_ledge_L": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.8, "probabilities": {"walk_right": 0.8}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        _sample_state(level=1, room=2, col=0, row=1, have_sword=0),  # initial
        _sample_state(level=1, room=2, col=0, row=1, have_sword=0),  # turn 1: at rm=2, r=1, c=0
        _sample_state(level=1, room=2, col=1, row=1, have_sword=0),  # post turn 1: bounced to c=1 on failed climb!
        _sample_state(level=1, room=2, col=1, row=1, have_sword=0),  # turn 2: climb_ledge_L must STILL be masked!
        _sample_state(level=1, room=3, col=0, row=1, have_sword=0),  # post turn 2: room changed -> resets
        _sample_state(level=2, room=5, have_sword=0),  # turn 3: cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "failed", "reason": "max_retries"},
        {"status": "reached", "reason": "room_changed"},
    ]

    summary = run_decisions_loop(bridge, policy, max_turns=3)
    self.assertTrue(summary["cleared"])
    turn2_criteria = mock_client.decisions.create.call_args_list[1].kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("climb_ledge_L", turn2_criteria)
    self.assertIn("walk_right", turn2_criteria)

  def test_decide_masks_wall_edge_walk_not_climb_and_lists_climbable_ledges(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={"action": {"choice": "climb_ledge_L", "confidence": 0.9, "probabilities": {"climb_ledge_L": 0.9}}}
    )
    policy = DecisionsPolicy(client=mock_client)
    state = _sample_state(room=2, col=0, row=1, grid=["._________", "W.........", "WWWWWWWWWW"])
    action, _, _, _ = policy.decide(state, {2}, [])
    self.assertEqual(action, "climb_ledge_L")
    call_kwargs = mock_client.decisions.create.call_args.kwargs
    criteria = call_kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("walk_left", criteria)
    self.assertIn("climb_ledge_L", criteria)
    self.assertIn("climbable_ledges: (r=0 c=0 -> climb_ledge_L from c=1)", call_kwargs["input"])

    right_wall = _sample_state(room=2, col=9, row=1, grid=["_________.", ".........W", "WWWWWWWWWW"])
    policy.decide(right_wall, {2}, [])
    right_criteria = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("walk_right", right_criteria)
    self.assertIn("climb_ledge_R", right_criteria)

  def test_decide_masks_unarmed_entry_into_known_guard_rooms(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}
    )
    policy = DecisionsPolicy(client=mock_client)
    state = _sample_state(room=2, col=5, row=1, have_sword=0)
    policy.decide(state, {2, 3}, [], guard_rooms=[3])
    criteria_r = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    for act in (
        "walk_right",
        "step_to_edge_R",
        "running_jump_R",
        "climb_ledge_R",
        "standing_jump_R",
        "safe_hang_drop_R",
    ):
      self.assertNotIn(act, criteria_r)
    self.assertIn("walk_left", criteria_r)

    state_l = _sample_state(room=1, col=4, row=1, have_sword=0)
    policy.decide(state_l, {1, 2}, [], guard_rooms=[2])
    criteria_l = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    for act in (
        "walk_left",
        "step_to_edge_L",
        "running_jump_L",
        "climb_ledge_L",
        "standing_jump_L",
        "safe_hang_drop_L",
    ):
      self.assertNotIn(act, criteria_l)
    self.assertIn("walk_right", criteria_l)

    state_armed = _sample_state(room=2, col=8, row=1, have_sword=1)
    policy.decide(state_armed, {2, 3}, [], guard_rooms=[3])
    criteria_armed = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertIn("walk_right", criteria_armed)

  def test_execute_action_never_crosses_into_guard_room_when_unarmed(self) -> None:
    bridge = mock.MagicMock()
    state_r = _sample_state(room=2, col=8, row=1, have_sword=0)
    status_r = execute_action(bridge, "walk_right", state_r, guard_rooms=[3])
    self.assertEqual(status_r, "blocked:guard_room_right")
    bridge.send_skill.assert_not_called()

    state_l = _sample_state(room=1, col=1, row=1, have_sword=0)
    status_l = execute_action(bridge, "walk_left", state_l, guard_rooms=[2])
    self.assertEqual(status_l, "blocked:guard_room_left")
    bridge.send_skill.assert_not_called()

    bridge.send_skill.return_value = {"status": "reached", "reason": "room_changed"}
    status_armed = execute_action(bridge, "walk_right", _sample_state(room=2, col=8, row=1, have_sword=1), guard_rooms=[3])
    self.assertEqual(status_armed, "reached:room_changed")
    bridge.send_skill.assert_called_once_with("walk_to", col=10)

  def test_decide_and_execute_block_button_sword_exit_across_pit_or_spikes(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={"action": {"choice": "running_jump_L", "confidence": 0.9, "probabilities": {"running_jump_L": 0.9}}}
    )
    policy = DecisionsPolicy(client=mock_client)
    state_btn_pit = _sample_state(room=4, col=7, row=1, grid=["__________", "W.B.._....", "WWWWWWWWWW"])
    policy.decide(state_btn_pit, {4}, [])
    criteria = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("press_button", criteria)
    self.assertIn("safe_hang_drop_L", criteria)
    self.assertNotIn("safe_hang_drop_R", criteria)

    bridge = mock.MagicMock()
    self.assertEqual(execute_action(bridge, "press_button", state_btn_pit), "blocked:hazard_between_kid_and_button")
    bridge.send_skill.assert_not_called()

    state_sword_spikes = _sample_state(room=6, col=1, row=1, grid=["__________", "W...s..S..", "WWWWWWWWWW"])
    self.assertEqual(execute_action(bridge, "pickup_sword", state_sword_spikes), "blocked:hazard_between_kid_and_sword")
    bridge.send_skill.assert_not_called()

    state_exit_pit = _sample_state(
        room=9,
        col=1,
        row=1,
        have_sword=1,
        grid=["__________", "W.._...EE.", "WWWWWWWWWW"],
        gates=[{"type": "exit_door", "col": 7, "row": 1, "tile_id": 16, "is_open": True}],
    )
    self.assertEqual(execute_action(bridge, "enter_exit_door", state_exit_pit), "blocked:hazard_between_kid_and_exit")
    bridge.send_skill.assert_not_called()

  def test_run_decisions_loop_marks_wall_blocked_exit_unless_boundary_ledge_exists(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}),
    ]
    mock_client.models.generate_content.return_value = SimpleNamespace(text="Explore.")
    policy = DecisionsPolicy(client=mock_client)
    planner = StrategistPlanner(client=mock_client)

    # Turn 1: wall_blocked with NO boundary ledge -> marks left->2 BLOCKED on frontier_summary for turn 2.
    s_no_ledge = _sample_state(level=1, room=1, col=0, row=1, grid=["WWWWWWWWWW", "T.........", "WWWWWWWWWW"])
    s_no_ledge["left_edge_col"] = "WWW"
    s_no_ledge["right_edge_col"] = "..."
    s_with_ledge = _sample_state(level=1, room=2, col=0, row=1, grid=["__WWWW__WW", "T.........", "WWWWWWWWWW"])
    s_with_ledge["room_links"] = {"left": 6, "right": 3, "up": 0, "down": 0}
    s_with_ledge["left_edge_col"] = "PWW"

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_no_ledge,   # initial
        s_no_ledge,   # turn 1 -> walk_left -> stopped:wall_blocked -> mark left BLOCKED
        s_no_ledge,   # post turn 1
        s_no_ledge,   # turn 2 -> replan sees left->2(BLOCKED) in frontier_summary
        _sample_state(level=2, room=5),  # post turn 2 -> cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "stopped", "reason": "wall_blocked"},
        {"status": "reached", "reason": "room_changed"},
    ]

    summary = run_decisions_loop(bridge, policy, max_turns=2, planner=planner)
    self.assertTrue(summary["cleared"])
    turn2_prompt = mock_client.decisions.create.call_args_list[1].kwargs["input"]
    self.assertIn("left->2(BLOCKED)", turn2_prompt)

    # Now verify when a boundary ledge EXISTS, stopped:wall_blocked does NOT mark left BLOCKED.
    mock_client2 = mock.MagicMock()
    mock_client2.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "climb_ledge_L", "confidence": 0.9, "probabilities": {"climb_ledge_L": 0.9}}}),
    ]
    policy2 = DecisionsPolicy(client=mock_client2)
    bridge2 = mock.MagicMock()
    bridge2.get_state.side_effect = [
        s_with_ledge,
        s_with_ledge,
        s_with_ledge,
        s_with_ledge,
        _sample_state(level=2, room=5),
    ]
    bridge2.send_skill.side_effect = [
        {"status": "stopped", "reason": "wall_blocked"},
        {"status": "ok", "reason": "climbed"},
    ]
    run_decisions_loop(bridge2, policy2, max_turns=2)
    turn2_prompt_ledge = mock_client2.decisions.create.call_args_list[1].kwargs["input"]
    self.assertNotIn("left->6(BLOCKED)", turn2_prompt_ledge)
    self.assertIn("left->6(NEW)", turn2_prompt_ledge)

  def test_run_decisions_loop_per_row_blocked_exit_keeps_r0_open(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "climb_ledge_L", "confidence": 0.9, "probabilities": {"climb_ledge_L": 0.9}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_rm1_r1 = _sample_state(
        level=1, room=1, col=1, row=1,
        grid=["..........", "G.........", "W........W"],
    )
    s_rm1_r1["room_links"] = {"left": 5, "right": 0, "up": 0, "down": 0}
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_rm1_r1,
        s_rm1_r1,
        s_rm1_r1,
        s_rm1_r1,
        _sample_state(level=2, room=5),
    ]
    bridge.send_skill.side_effect = [
        {"status": "stopped", "reason": "wall_blocked"},
        {"status": "ok", "reason": "climbed"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=2)
    self.assertTrue(summary["cleared"])
    turn2_prompt = mock_client.decisions.create.call_args_list[1].kwargs["input"]
    self.assertIn("left(r0)->5(NEW)", turn2_prompt)
    self.assertNotIn("left->5(BLOCKED)", turn2_prompt)

  @mock.patch("pop_agent.decisions_policy.time.sleep")
  def test_run_decisions_loop_records_fatal_pit_and_masks_on_future_life(
      self, mock_sleep: mock.MagicMock
  ) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "safe_hang_drop_R", "confidence": 0.9, "probabilities": {"safe_hang_drop_R": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "running_jump_R", "confidence": 0.9, "probabilities": {"running_jump_R": 0.9}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_rm8_r2 = _sample_state(
        level=1, room=8, col=3, row=2,
        grid=["WWWWWWWWWW", "W........W", "W..._....W"],
    )
    s_dead_below = _sample_state(
        level=1, room=12, col=4, row=2, alive=False,
        grid=["W..._....W", "W..._....W", "W........W"],
    )
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_rm8_r2,      # initial
        s_rm8_r2,      # turn 1: safe_hang_drop_R
        s_dead_below,  # post turn 1: fell into room 12 & died
        s_dead_below,  # turn 2: alive=False -> restart + record (8, 2, safe_hang_drop_R)
        s_rm8_r2,      # turn 3: back at rm8 r2 -> safe_hang_drop_R must be masked!
        _sample_state(level=2, room=5),  # post turn 3 -> cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "ok", "reason": "dropped"},
        {"status": "ok", "reason": "jumped"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=3)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["deaths"], 1)
    self.assertGreaterEqual(mock_sleep.call_count, 2)
    turn3_criteria = mock_client.decisions.create.call_args_list[1].kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("safe_hang_drop_R", turn3_criteria)
    self.assertIn("running_jump_R", turn3_criteria)

  @mock.patch("pop_agent.decisions_policy.time.sleep")
  def test_run_decisions_loop_does_not_mark_guard_kill_as_fatal_pit(
      self, mock_sleep: mock.MagicMock
  ) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_rm1_armed = _sample_state(level=1, room=1, col=8, row=1, have_sword=1)
    s_rm2_guard_dead = _sample_state(level=1, room=2, col=1, row=1, alive=False, have_sword=1)
    s_rm2_guard_dead["guard"] = {"room": 2, "col": 5, "row": 1, "x": 120, "hp": 3, "alive": True}
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_rm1_armed,
        s_rm1_armed,
        s_rm2_guard_dead,
        s_rm2_guard_dead,
        s_rm1_armed,
        _sample_state(level=2, room=5, have_sword=1),
    ]
    bridge.send_skill.return_value = {"status": "reached", "reason": "room_changed"}
    summary = run_decisions_loop(bridge, policy, max_turns=3)
    self.assertTrue(summary["cleared"])
    self.assertGreaterEqual(mock_sleep.call_count, 2)
    turn3_criteria = mock_client.decisions.create.call_args_list[1].kwargs["questions"]["action"]["criteria"]
    self.assertIn("walk_right", turn3_criteria)

  def test_run_decisions_loop_marks_closed_border_gate_blocked_on_running_jump_bounce(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "running_jump_L", "confidence": 0.9, "probabilities": {"running_jump_L": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    # rm=1 r=0: closed gate 'G' at left_edge_col[0] (without chasm); r=1 has wall blocking left.
    s_rm1_r0 = _sample_state(
        level=1,
        room=1,
        col=2,
        row=0,
        grid=["........WW", "W........W", "W........W"],
    )
    s_rm1_r0["room_links"] = {"left": 5, "right": 2, "up": 0, "down": 0}
    s_rm1_r0["left_edge_col"] = "GWW"
    s_rm1_r1 = {**s_rm1_r0, "kid": {**s_rm1_r0["kid"], "row": 1, "col": 1}}

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_rm1_r0,  # initial
        s_rm1_r0,  # turn 1: running_jump_L
        s_rm1_r1,  # post turn 1: bounced off G and dropped to r=1
        s_rm1_r1,  # turn 2: frontier must show left->5(BLOCKED)
        _sample_state(level=2, room=5),  # post turn 2: cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "ok", "reason": "jumped_dropped_row"},
        {"status": "reached", "reason": "room_changed"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=2)
    self.assertTrue(summary["cleared"])
    turn2_prompt = mock_client.decisions.create.call_args_list[1].kwargs["input"]
    self.assertIn("left->5(BLOCKED)", turn2_prompt)

    # Mirror: running_jump_R staying in same room against right_edge_col[row] == 'G'.
    mock_client_r = mock.MagicMock()
    mock_client_r.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "running_jump_R", "confidence": 0.9, "probabilities": {"running_jump_R": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),
    ]
    policy_r = DecisionsPolicy(client=mock_client_r)
    s_rm3_r0 = _sample_state(
        level=1,
        room=3,
        col=7,
        row=0,
        grid=["WW........", "W........W", "W........W"],
    )
    s_rm3_r0["room_links"] = {"left": 1, "right": 7, "up": 0, "down": 0}
    s_rm3_r0["right_edge_col"] = "GWW"
    bridge_r = mock.MagicMock()
    bridge_r.get_state.side_effect = [
        s_rm3_r0,
        s_rm3_r0,
        s_rm3_r0,  # stayed in same room
        s_rm3_r0,
        _sample_state(level=2, room=5),
    ]
    bridge_r.send_skill.side_effect = [
        {"status": "ok", "reason": "jumped"},
        {"status": "reached", "reason": "room_changed"},
    ]
    summary_r = run_decisions_loop(bridge_r, policy_r, max_turns=2)
    self.assertTrue(summary_r["cleared"])
    turn2_prompt_r = mock_client_r.decisions.create.call_args_list[1].kwargs["input"]
    self.assertIn("right->7(BLOCKED)", turn2_prompt_r)

  @mock.patch("pop_agent.strategist.time.monotonic")
  def test_strategist_cooldown_skips_api_for_seen_rooms_unless_new_room(
      self, mock_monotonic: mock.MagicMock
  ) -> None:
    mock_monotonic.side_effect = [
        10.0, 10.0, 10.2,  # call 1 (rm1): now=10.0, t0=10.0, t1=10.2
        13.0,              # call 2 (rm1, seen, 2.8s < 8.0s) -> skipped!
        14.0, 14.0, 14.3,  # call 3 (rm5, brand-new room) -> hits API!
        17.0,              # call 4 (rm1, seen, 2.7s < 8.0s) -> skipped!
        23.0, 23.0, 23.2,  # call 5 (rm1, seen, 8.7s >= 8.0s) -> hits API!
    ]
    mock_client = mock.MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(text="Plan 1: explore left."),
        SimpleNamespace(text="Plan 2: found new room 5."),
        SimpleNamespace(text="Plan 3: cooldown elapsed."),
    ]
    planner = StrategistPlanner(client=mock_client, min_interval_s=8.0)
    emap = ExploredMap()
    s1 = _sample_state(room=1, have_sword=0)
    s5 = _sample_state(room=5, have_sword=0)
    emap.update(s1)
    frontier = "frontier_exits: here@rm1: down->2\nknown_targets: Sword(S)@rm5: go left"

    sub1, lat1 = planner.plan(s1, emap, [], frontier_summary=frontier)
    self.assertEqual(sub1, "Plan 1: explore left.")
    self.assertGreater(lat1, 0.0)

    sub2, lat2 = planner.plan(s1, emap, [], frontier_summary=frontier)
    self.assertEqual(lat2, 0.0)
    self.assertIn("frontier_exits: here@rm1: down->2", sub2)

    emap.update(s5)
    sub3, lat3 = planner.plan(s5, emap, [], frontier_summary=frontier)
    self.assertEqual(sub3, "Plan 2: found new room 5.")
    self.assertGreater(lat3, 0.0)

    sub4, lat4 = planner.plan(s1, emap, [], frontier_summary=frontier)
    self.assertEqual(lat4, 0.0)
    self.assertIn("Sword(S)@rm5", sub4)

    sub5, lat5 = planner.plan(s1, emap, [], frontier_summary=frontier)
    self.assertEqual(sub5, "Plan 3: cooldown elapsed.")
    self.assertGreater(lat5, 0.0)
    self.assertEqual(mock_client.models.generate_content.call_count, 3)

  def test_spike_pit_masks_safe_hang_drop_in_decide_and_emits_lethal_hint(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={"action": {"choice": "running_jump_L", "confidence": 0.91, "probabilities": {"running_jump_L": 0.91}}}
    )
    policy = DecisionsPolicy(client=mock_client)
    state = _sample_state(
        room=6,
        col=5,
        row=0,
        grid=["W.._......", "W.._......", "W..s......"],
    )
    action, _, _, _ = policy.decide(state, {6}, [])
    self.assertEqual(action, "running_jump_L")
    call_kwargs = mock_client.decisions.create.call_args.kwargs
    self.assertNotIn("safe_hang_drop_L", call_kwargs["questions"]["action"]["criteria"])
    self.assertIn("SPIKE_PIT_at_col=3(LETHAL! DO NOT DROP — jump over!)", call_kwargs["input"])
    self.assertNotIn("use safe_hang_drop", call_kwargs["input"])

  def test_run_decisions_loop_press_button_clears_blocked_exits(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "press_button", "confidence": 0.95, "probabilities": {"press_button": 0.95}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.95, "probabilities": {"walk_left": 0.95}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_rm1_blocked = _sample_state(
        level=1, room=1, col=1, row=1,
        grid=["WWWWWWWWWW", "G.B.......", "WWWWWWWWWW"],
    )
    s_rm1_blocked["room_links"] = {"left": 5, "right": 0, "up": 0, "down": 0}
    s_rm1_blocked["left_edge_col"] = "W.W"
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_rm1_blocked,  # initial
        s_rm1_blocked,  # turn 1: walk_left -> stopped:wall_blocked -> marks left->5 BLOCKED
        s_rm1_blocked,  # post turn 1
        s_rm1_blocked,  # turn 2: press_button -> clears blocked_exits!
        s_rm1_blocked,  # post turn 2
        s_rm1_blocked,  # turn 3: frontier must show left->5(NEW), NOT BLOCKED!
        _sample_state(level=2, room=5),  # post turn 3 -> cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "stopped", "reason": "wall_blocked"},
        {"status": "ok", "reason": "reached"},
        {"status": "reached", "reason": "room_changed"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=3)
    self.assertTrue(summary["cleared"])
    turn2_prompt = mock_client.decisions.create.call_args_list[1].kwargs["input"]
    turn3_prompt = mock_client.decisions.create.call_args_list[2].kwargs["input"]
    self.assertIn("left->5(BLOCKED)", turn2_prompt)
    self.assertIn("left->5(NEW)", turn3_prompt)
    self.assertNotIn("left->5(BLOCKED)", turn3_prompt)

  def test_solid_ceiling_and_floor_hide_phantom_up_and_down_links(self) -> None:
    policy = DecisionsPolicy(client=mock.MagicMock())
    emap = ExploredMap()

    solid_rm6 = _sample_state(
        room=6,
        col=4,
        row=1,
        grid=["..........", "W........W", "WWWWWWWWWW"],
    )
    solid_rm6["room_links"] = {"left": 8, "right": 2, "up": 5, "down": 7}
    solid_rm6["above_bottom_row"] = "WWT+.LPDWW"

    formatted_solid = policy.format_state(solid_rm6, {6}, [])
    self.assertIn("links: L=8 R=2 U=0 D=0", formatted_solid)
    emap.update(solid_rm6)
    summary_solid = emap.format_summary(solid_rm6, [])
    self.assertNotIn("U->5", summary_solid)
    self.assertNotIn("D->7", summary_solid)

    open_rm6 = {
        **solid_rm6,
        "above_bottom_row": "WWWW._WWWW",
        "grid": ["..........", "W........W", "WW..L...WW"],
    }
    formatted_open = policy.format_state(open_rm6, {6}, [])
    self.assertIn("links: L=8 R=2 U=5 D=7", formatted_open)
    emap.update(open_rm6)
    summary_open = emap.format_summary(open_rm6, [])
    self.assertIn("U->5(UNVISITED)", summary_open)
    self.assertIn("D->7(UNVISITED)", summary_open)

  def test_format_state_emits_unpressed_button_and_closed_border_gates(self) -> None:
    policy = DecisionsPolicy(client=mock.MagicMock())
    state = _sample_state(
        room=8,
        col=6,
        row=1,
        grid=["___.......", "..._...B..", "WWWWWWWWWW"],
    )
    state["room_links"] = {"left": 7, "right": 9, "up": 0, "down": 0}
    state["left_edge_col"] = "GWW"
    state["right_edge_col"] = "WGG"

    unpressed_text = policy.format_state(state, {8}, [], pressed_buttons=set())
    self.assertIn(
        "UNPRESSED_BUTTON_ON_ROW: (r=1 c=7) — use press_button now to open gates/exit_doors before leaving!",
        unpressed_text,
    )
    self.assertIn(
        "closed_border_gates: left(r=0)->rm7 [CLOSED — find & press button B to open!]",
        unpressed_text,
    )
    self.assertIn(
        "right(r=1)->rm9 [CLOSED — find & press button B to open!]",
        unpressed_text,
    )

    pressed_open_state = {**state, "left_edge_col": "OWW", "right_edge_col": "WWW"}
    pressed_text = policy.format_state(pressed_open_state, {8}, [], pressed_buttons={(8, 1, 7)})
    self.assertNotIn("UNPRESSED_BUTTON_ON_ROW:", pressed_text)
    self.assertNotIn("closed_border_gates:", pressed_text)
    self.assertIn("buttons: (r=1 c=7 pressed)", pressed_text)

    # Button across a pit is NOT directly reachable -> no UNPRESSED_BUTTON_ON_ROW.
    across_pit = {**state, "kid": {**state["kid"], "col": 1}}
    self.assertNotIn("UNPRESSED_BUTTON_ON_ROW:", policy.format_state(across_pit, {8}, []))

  @mock.patch("pop_agent.decisions_policy.time.sleep")
  def test_run_decisions_loop_tracks_pressed_buttons_and_resets_on_death(
      self, mock_sleep: mock.MagicMock
  ) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "press_button", "confidence": 0.95, "probabilities": {"press_button": 0.95}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "press_button", "confidence": 0.95, "probabilities": {"press_button": 0.95}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_rm8_closed = _sample_state(
        level=1, room=8, col=6, row=1,
        grid=["___.......", "..._...B..", "WWWWWWWWWW"],
    )
    s_rm8_closed["room_links"] = {"left": 7, "right": 9, "up": 0, "down": 0}
    s_rm8_closed["left_edge_col"] = "GWW"
    s_rm8_open = {**s_rm8_closed, "left_edge_col": "OWW", "kid": {**s_rm8_closed["kid"], "col": 7}}
    s_dead = {**s_rm8_open, "kid": {**s_rm8_open["kid"], "alive": False}}

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_rm8_closed,  # initial
        s_rm8_closed,  # turn 1: press_button -> records (8, 1, 7)
        s_rm8_open,    # post turn 1: gate opened
        s_rm8_open,    # turn 2: press_button MUST be masked; chooses walk_right
        s_dead,        # post turn 2: died
        s_dead,        # turn 3: alive=False -> restart_level + reset_dynamic_state()
        s_rm8_closed,  # turn 4: back alive -> press_button MUST be allowed again!
        _sample_state(level=2, room=5),  # post turn 4 -> cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "ok", "reason": "reached"},
        {"status": "ok", "reason": "died"},
        {"status": "ok", "reason": "reached"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=4)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["deaths"], 1)
    self.assertGreaterEqual(mock_sleep.call_count, 2)

    turn1_prompt = mock_client.decisions.create.call_args_list[0].kwargs["input"]
    self.assertIn("UNPRESSED_BUTTON_ON_ROW: (r=1 c=7)", turn1_prompt)
    self.assertIn("closed_border_gates: left(r=0)->rm7", turn1_prompt)

    turn2_criteria = mock_client.decisions.create.call_args_list[1].kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("press_button", turn2_criteria)

    turn4_kwargs = mock_client.decisions.create.call_args_list[2].kwargs
    self.assertIn("press_button", turn4_kwargs["questions"]["action"]["criteria"])
    self.assertIn("UNPRESSED_BUTTON_ON_ROW: (r=1 c=7)", turn4_kwargs["input"])

  def test_immediate_repeat_press_button_is_masked_on_same_room_row(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={"action": {"choice": "standing_jump_L", "confidence": 0.9, "probabilities": {"standing_jump_L": 0.9}}}
    )
    policy = DecisionsPolicy(client=mock_client)
    state_closed = _sample_state(
        room=8,
        col=6,
        row=1,
        grid=["___.......", "..._...B..", "WWWWWWWWWW"],
    )
    state_closed["left_edge_col"] = "GWW"

    # Immediate previous turn on (8, 1) was press_button -> mask press_button & hide UNPRESSED_BUTTON_ON_ROW.
    repeat_hist = [(8, 6, 1, "press_button", "pressed_button_col_7")]
    action, _, _, _ = policy.decide(state_closed, {8}, repeat_hist, pressed_buttons={(8, 1, 7)})
    self.assertEqual(action, "standing_jump_L")
    call_kwargs = mock_client.decisions.create.call_args.kwargs
    self.assertNotIn("press_button", call_kwargs["questions"]["action"]["criteria"])
    self.assertNotIn("UNPRESSED_BUTTON_ON_ROW:", call_kwargs["input"])

    # Different row or non-press_button previous turn -> press_button allowed & UNPRESSED_BUTTON_ON_ROW shown.
    other_action_hist = [(8, 7, 1, "standing_jump_L", "ok:jumped")]
    policy.decide(state_closed, {8}, other_action_hist, pressed_buttons={(8, 1, 7)})
    call_kwargs2 = mock_client.decisions.create.call_args.kwargs
    self.assertIn("press_button", call_kwargs2["questions"]["action"]["criteria"])
    self.assertIn("UNPRESSED_BUTTON_ON_ROW: (r=1 c=7)", call_kwargs2["input"])

  def test_run_decisions_loop_reenables_timed_button_when_border_gate_closes(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "press_button", "confidence": 0.95, "probabilities": {"press_button": 0.95}}}),
        SimpleNamespace(answers={"action": {"choice": "standing_jump_L", "confidence": 0.9, "probabilities": {"standing_jump_L": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "press_button", "confidence": 0.95, "probabilities": {"press_button": 0.95}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_closed = _sample_state(
        level=1, room=8, col=6, row=1,
        grid=["___.......", "..._...B..", "WWWWWWWWWW"],
    )
    s_closed["room_links"] = {"left": 7, "right": 9, "up": 0, "down": 0}
    s_closed["left_edge_col"] = "GWW"
    s_open = {**s_closed, "left_edge_col": "OWW", "kid": {**s_closed["kid"], "col": 7, "x": 58 + 7 * 14}}
    s_reclosed = {**s_closed, "kid": {**s_closed["kid"], "col": 5, "x": 58 + 5 * 14}}

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_closed,   # initial
        s_closed,   # turn 1: press_button
        s_open,     # post turn 1: border gate opened
        s_open,     # turn 2: press_button masked; picks standing_jump_L
        s_reclosed, # post turn 2: timed gate closed back to 'G'
        s_reclosed, # turn 3: press_button MUST be re-enabled + UNPRESSED_BUTTON_ON_ROW!
        _sample_state(level=2, room=7),  # post turn 3 -> cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "ok", "reason": "reached"},
        {"status": "ok", "reason": "jumped"},
        {"status": "ok", "reason": "reached"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=3)
    self.assertTrue(summary["cleared"])

    turn2_kwargs = mock_client.decisions.create.call_args_list[1].kwargs
    self.assertNotIn("press_button", turn2_kwargs["questions"]["action"]["criteria"])
    turn3_kwargs = mock_client.decisions.create.call_args_list[2].kwargs
    self.assertIn("press_button", turn3_kwargs["questions"]["action"]["criteria"])
    self.assertIn("UNPRESSED_BUTTON_ON_ROW: (r=1 c=7)", turn3_kwargs["input"])

  def test_run_decisions_loop_post_button_fast_path_skips_strategist_for_3_turns(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(text="Press button to open left border gate."),
        SimpleNamespace(text="Continue exploring room 7."),
    ]
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "press_button", "confidence": 0.95, "probabilities": {"press_button": 0.95}}}),
        SimpleNamespace(answers={"action": {"choice": "standing_jump_L", "confidence": 0.9, "probabilities": {"standing_jump_L": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    planner = StrategistPlanner(client=mock_client)

    s_closed = _sample_state(
        level=1, room=8, col=6, row=1,
        grid=["___.......", "..._...B..", "WWWWWWWWWW"],
    )
    s_closed["room_links"] = {"left": 7, "right": 9, "up": 0, "down": 0}
    s_closed["left_edge_col"] = "GWW"
    s_open = {**s_closed, "left_edge_col": "OWW", "kid": {**s_closed["kid"], "col": 7, "x": 58 + 7 * 14}}
    s_after_jump = {**s_open, "kid": {**s_open["kid"], "col": 2, "x": 58 + 2 * 14}}
    s_rm7 = _sample_state(level=1, room=7, col=9, row=1)
    s_rm6 = _sample_state(level=1, room=6, col=9, row=1)

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_closed,      # initial
        s_closed,      # turn 1: calls strategist #1, picks press_button
        s_open,        # post turn 1: left_edge_col GWW -> OWW (gate_changed!)
        s_open,        # turn 2: skip #1 (no strategist call despite gate_changed)
        s_after_jump,  # post turn 2
        s_after_jump,  # turn 3: skip #2
        s_rm7,         # post turn 3 (entered rm7)
        s_rm7,         # turn 4: skip #3 (even on room change, fast path still active)
        s_rm6,         # post turn 4 (entered rm6)
        s_rm6,         # turn 5: fast path expired -> calls strategist #2!
        _sample_state(level=2, room=5),  # post turn 5 -> cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "ok", "reason": "reached"},
        {"status": "ok", "reason": "jumped"},
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "reached"},
        {"status": "reached", "reason": "room_changed"},
    ]

    summary = run_decisions_loop(bridge, policy, max_turns=5, planner=planner)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["planner_calls"], 2)
    self.assertEqual(mock_client.models.generate_content.call_count, 2)

  def test_format_state_surfaces_open_border_gates(self) -> None:
    policy = DecisionsPolicy(client=mock.MagicMock())
    state = _sample_state(
        room=8,
        col=7,
        row=1,
        grid=["___.......", "..._...B..", "WWWWWWWWWW"],
    )
    state["room_links"] = {"left": 7, "right": 9, "up": 0, "down": 0}
    state["left_edge_col"] = "OWW"
    state["right_edge_col"] = "WWW"

    prompt = policy.format_state(state, {8}, [])
    self.assertIn(
        "open_border_gates: left(r=0)->rm7 [OPEN NOW — move left immediately before it closes!]",
        prompt,
    )
    self.assertNotIn("closed_border_gates:", prompt)
    self.assertIn("pit_left=1_tile(use standing_jump_L)", prompt)

  def test_format_state_emits_target_exit_dir_and_suppresses_noop_buttons(self) -> None:
    policy = DecisionsPolicy(client=mock.MagicMock())
    state = _sample_state(
        room=8,
        col=5,
        row=0,
        grid=["......B...", "..._...B..", "WWWWWWWWWW"],
    )
    state["room_links"] = {"left": 7, "right": 9, "up": 0, "down": 0}
    state["left_edge_col"] = "GWW"

    prompt = policy.format_state(
        state,
        {8},
        [],
        pressed_buttons={(8, 0, 6), (8, 1, 7)},
        noop_buttons={(8, 0, 6)},
        target_exit_dir="DOWN",
    )
    self.assertIn("target_exit_dir: DOWN\n", prompt)
    self.assertIn("buttons: (r=0 c=6 pressed), (r=1 c=7)", prompt)
    self.assertNotIn("UNPRESSED_BUTTON_ON_ROW:", prompt)

  @mock.patch("pop_agent.decisions_policy.time.sleep")
  def test_run_decisions_loop_marks_noop_button_when_gate_unchanged(
      self, mock_sleep: mock.MagicMock
  ) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "press_button", "confidence": 0.95, "probabilities": {"press_button": 0.95}}}),
        SimpleNamespace(answers={"action": {"choice": "safe_hang_drop_L", "confidence": 0.9, "probabilities": {"safe_hang_drop_L": 0.9}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_r0_closed = _sample_state(
        level=1, room=8, col=5, row=0,
        grid=[".._...B...", "..._...B..", "WWWWWWWWWW"],
    )
    s_r0_closed["room_links"] = {"left": 7, "right": 9, "up": 0, "down": 0}
    s_r0_closed["left_edge_col"] = "GWW"
    s_r0_after_noop = {**s_r0_closed, "kid": {**s_r0_closed["kid"], "col": 6, "x": 58 + 6 * 14}}

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_r0_closed,      # initial
        s_r0_closed,      # turn 1: press_button at (8, 0, 6)
        s_r0_after_noop,  # post turn 1: left_edge_col still GWW -> noop_button!
        s_r0_after_noop,  # turn 2: press_button MUST be masked despite GWW; chooses safe_hang_drop_L
        _sample_state(level=2, room=5),  # post turn 2 -> cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "ok", "reason": "reached"},
        {"status": "ok", "reason": "dropped"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=2)
    self.assertTrue(summary["cleared"])
    self.assertEqual(mock_client.decisions.create.call_count, 2)
    second_call_prompt = mock_client.decisions.create.call_args_list[1].kwargs["input"]
    self.assertNotIn("UNPRESSED_BUTTON_ON_ROW:", second_call_prompt)
    self.assertIn("(r=0 c=6 pressed)", second_call_prompt)
    second_call_criteria = mock_client.decisions.create.call_args_list[1].kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("press_button", second_call_criteria)
    self.assertEqual(mock_sleep.call_count, 0)

  @mock.patch("pop_agent.decisions_policy.time.sleep")
  def test_run_decisions_loop_masks_press_button_after_timeout_or_failure(
      self, mock_sleep: mock.MagicMock
  ) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "press_button", "confidence": 0.9, "probabilities": {"press_button": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_rm20 = _sample_state(
        level=1, room=20, col=1, row=1,
        grid=["WWWWWWWWWW", "......B...", "WWWWWWWWWW"],
    )
    s_rm20_moved = {**s_rm20, "kid": {**s_rm20["kid"], "col": 3, "x": 58 + 3 * 14}}

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_rm20,        # initial
        s_rm20,        # turn 1: press_button -> timeout:timeout even after walking >4px
        s_rm20_moved,  # post turn 1: same (room=20, row=1)
        s_rm20_moved,  # turn 2: press_button MUST be masked in blocked_actions!
        _sample_state(level=2, room=5),  # post turn 2 -> cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "timeout", "reason": "timeout"},
        {"status": "reached", "reason": "room_changed"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=2)
    self.assertTrue(summary["cleared"])
    self.assertEqual(mock_client.decisions.create.call_count, 2)
    second_call_criteria = mock_client.decisions.create.call_args_list[1].kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("press_button", second_call_criteria)
    self.assertEqual(mock_sleep.call_count, 0)

  def test_run_decisions_loop_does_not_mask_walk_left_after_timeout_with_meaningful_move(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.95, "probabilities": {"walk_left": 0.95}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_rm20_c6 = _sample_state(level=1, room=20, col=6, row=1)
    s_rm20_c0 = _sample_state(level=1, room=20, col=0, row=1)

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_rm20_c6,  # initial
        s_rm20_c6,  # turn 1: walk_left from c=6 -> c=0 hits timeout:timeout
        s_rm20_c0,  # post turn 1: abs(dx) == 84 >= 6 -> NOT a noop!
        s_rm20_c0,  # turn 2: walk_left MUST remain unmasked
        _sample_state(level=2, room=5),  # post turn 2 -> cleared
    ]
    bridge.send_skill.side_effect = [
        {"status": "timeout", "reason": "timeout"},
        {"status": "reached", "reason": "room_changed"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=2)
    self.assertTrue(summary["cleared"])
    self.assertEqual(mock_client.decisions.create.call_count, 2)
    second_call_criteria = mock_client.decisions.create.call_args_list[1].kwargs["questions"]["action"]["criteria"]
    self.assertIn("walk_left", second_call_criteria)

  def test_format_state_emits_at_open_left_and_right_exit_and_border_pit_guard(self) -> None:
    policy = DecisionsPolicy(client=mock.MagicMock())
    s_left = _sample_state(
        room=12,
        col=0,
        row=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
    )
    s_left["room_links"] = {"left": 11, "right": 13, "up": 0, "down": 0}
    s_left["left_edge_col"] = "W.W"
    prompt_left = policy.format_state(s_left, {12}, [])
    self.assertIn("AT_OPEN_LEFT_EXIT: use walk_left now to enter rm11!", prompt_left)
    self.assertNotIn("AT_OPEN_RIGHT_EXIT:", prompt_left)

    s_right = _sample_state(
        room=12,
        col=9,
        row=0,
        grid=[".........O", "WWWWWWWWWW", "WWWWWWWWWW"],
    )
    s_right["room_links"] = {"left": 11, "right": 13, "up": 0, "down": 0}
    s_right["right_edge_col"] = "OOW"
    prompt_right = policy.format_state(s_right, {12}, [])
    self.assertIn("AT_OPEN_RIGHT_EXIT: use walk_right now to enter rm13!", prompt_right)
    self.assertNotIn("AT_OPEN_LEFT_EXIT:", prompt_right)

    # Border pit across left_edge_col[0] suppresses AT_OPEN_LEFT_EXIT and emits warning.
    s_border_pit = _sample_state(
        room=12,
        col=0,
        row=0,
        grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"],
    )
    s_border_pit["room_links"] = {"left": 11, "right": 0, "up": 0, "down": 0}
    s_border_pit["left_edge_col"] = "_WW"
    prompt_pit = policy.format_state(s_border_pit, {12}, [])
    self.assertNotIn("AT_OPEN_LEFT_EXIT:", prompt_pit)
    self.assertIn("border_pit_left=unknown_width(do NOT blind-jump/walk left!)", prompt_pit)

    # Closed gate or unarmed guard room suppresses AT_OPEN_LEFT_EXIT.
    s_guard_left = {**s_left, "have_sword": 0}
    self.assertNotIn("AT_OPEN_LEFT_EXIT:", policy.format_state(s_guard_left, {12}, [], guard_rooms=[11]))
    s_closed_left = {**s_left, "left_edge_col": "WGW"}
    self.assertNotIn("AT_OPEN_LEFT_EXIT:", policy.format_state(s_closed_left, {12}, []))

  def test_format_state_emits_exit_down_on_row(self) -> None:
    policy = DecisionsPolicy(client=mock.MagicMock())
    # Row 2 with loose floor L -> emits EXIT_DOWN_ON_ROW pointing toward L.
    s_r2_loose = _sample_state(
        room=1, col=2, row=2,
        grid=["___.....WW", "W........W", "W....L...W"],
    )
    s_r2_loose["room_links"] = {"left": 5, "right": 0, "up": 0, "down": 2}
    s_r2_loose["below_top_row"] = ".........."
    prompt_loose = policy.format_state(s_r2_loose, {1}, [], target_exit_dir="DOWN")
    self.assertIn(
        "EXIT_DOWN_ON_ROW: loose_floor/pit at col=5 — walk_right onto col=5 (or safe_hang_drop) to drop into rm2!",
        prompt_loose,
    )

    # Row 2 with safe pit '_' -> emits EXIT_DOWN_ON_ROW; spikes below suppresses it.
    s_r2_pit = _sample_state(
        room=1, col=6, row=2,
        grid=["___.....WW", "W........W", "W..._....W"],
    )
    s_r2_pit["room_links"] = {"left": 0, "right": 0, "up": 0, "down": 2}
    s_r2_pit["below_top_row"] = ".........."
    prompt_pit = policy.format_state(s_r2_pit, {1}, [], target_exit_dir="DOWN")
    self.assertIn(
        "EXIT_DOWN_ON_ROW: loose_floor/pit at col=4 — walk_left onto col=4 (or safe_hang_drop) to drop into rm2!",
        prompt_pit,
    )
    s_r2_spikes = {**s_r2_pit, "below_top_row": "....s....."}
    self.assertNotIn("EXIT_DOWN_ON_ROW:", policy.format_state(s_r2_spikes, {1}, [], target_exit_dir="DOWN"))

    # Row < 2 with loose tile 'L' on row=2 and safe '_' pit on row=1 -> emits EXIT_DOWN_ON_ROW.
    s_r1_with_r2_loose = _sample_state(
        room=1, col=2, row=1,
        grid=["___.....WW", "W..._....W", "W....L...W"],
    )
    s_r1_with_r2_loose["room_links"] = {"left": 0, "right": 0, "up": 0, "down": 2}
    s_r1_with_r2_loose["below_top_row"] = ".........."
    prompt_r1 = policy.format_state(s_r1_with_r2_loose, {1}, [], target_exit_dir="DOWN")
    self.assertIn(
        "EXIT_DOWN_ON_ROW: loose_floor/pit at col=4 — walk_right onto col=4 (or safe_hang_drop) to drop into rm2!",
        prompt_r1,
    )

    # Non-DOWN target_exit_dir or wall between kid and L suppresses EXIT_DOWN_ON_ROW.
    self.assertNotIn("EXIT_DOWN_ON_ROW:", policy.format_state(s_r2_loose, {1}, [], target_exit_dir="LEFT"))
    s_r2_walled = _sample_state(
        room=1, col=2, row=2,
        grid=["___.....WW", "W........W", "W..W.L...W"],
    )
    s_r2_walled["room_links"] = {"left": 0, "right": 0, "up": 0, "down": 2}
    self.assertNotIn("EXIT_DOWN_ON_ROW:", policy.format_state(s_r2_walled, {1}, [], target_exit_dir="DOWN"))

  def test_decide_masks_wall_backed_pit_jumps(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}
    )
    policy = DecisionsPolicy(client=mock_client)
    state = _sample_state(
        room=14, col=4, row=0,
        grid=["W.....sW..", "WWWWWWWWWW", "WWWWWWWWWW"],
    )
    policy.decide(state, {14}, [])
    criteria = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("running_jump_R", criteria)
    self.assertNotIn("standing_jump_R", criteria)
    self.assertIn("walk_left", criteria)

  def test_is_noop_step_treats_failed_statuses_as_blocked_even_on_x_shift(self) -> None:
    self.assertTrue(is_noop_step((1, 1, 3), (1, 1, 2), 100, 86, "failed:did_not_drop"))
    self.assertTrue(is_noop_step((1, 1, 3), (1, 1, 1), 100, 72, "failed:no_pit_edge"))
    self.assertFalse(is_noop_step((1, 1, 3), (1, 1, 2), 100, 86, "failed:died"))
    self.assertFalse(is_noop_step((1, 1, 3), (1, 1, 2), 100, 86, "ok:reached"))

  def test_decide_stall_direction_guard_masks_opposing_vertical_actions(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}
    )
    policy = DecisionsPolicy(client=mock_client)
    state = _sample_state(
        room=1, col=4, row=1,
        grid=[".._.......", "..._._....", "WWWWWWWWWW"],
    )
    # Before 6 turns in room, vertical moves remain available.
    policy.decide(state, {1}, [], target_exit_dir="DOWN", turns_in_room=5)
    c_early = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertIn("climb_ledge_R", c_early)

    # At >= 6 turns with target_exit_dir=="DOWN", climb_ledge_L/R are masked.
    policy.decide(state, {1}, [], target_exit_dir="DOWN", turns_in_room=6)
    c_down = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("climb_ledge_L", c_down)
    self.assertNotIn("climb_ledge_R", c_down)
    self.assertIn("safe_hang_drop_R", c_down)

    # At >= 6 turns with target_exit_dir=="UP", safe_hang_drop_L/R are masked.
    policy.decide(state, {1}, [], target_exit_dir="UP", turns_in_room=6)
    c_up = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("safe_hang_drop_L", c_up)
    self.assertNotIn("safe_hang_drop_R", c_up)
    self.assertIn("climb_ledge_R", c_up)

  def test_run_decisions_loop_keeps_blocked_actions_across_row_bounce_until_room_change(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "safe_hang_drop_R", "confidence": 0.9, "probabilities": {"safe_hang_drop_R": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "climb_ledge_L", "confidence": 0.9, "probabilities": {"climb_ledge_L": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "safe_hang_drop_R", "confidence": 0.9, "probabilities": {"safe_hang_drop_R": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}),
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_r1_c3 = _sample_state(level=1, room=1, col=3, row=1, grid=["..._......", "...._.....", "WWWWWWWWWW"])
    s_r1_c2 = _sample_state(level=1, room=1, col=2, row=1, grid=["..._......", "...._.....", "WWWWWWWWWW"])
    s_r0_c3 = _sample_state(level=1, room=1, col=3, row=0, grid=["..._......", "...._.....", "WWWWWWWWWW"])
    s_rm2_c9 = _sample_state(level=1, room=2, col=9, row=1, grid=["..._......", "...._.....", "WWWWWWWWWW"])
    s_r1_c3_back = _sample_state(level=1, room=1, col=3, row=1, grid=["..._......", "...._.....", "WWWWWWWWWW"])

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_r1_c3,       # initial
        s_r1_c3,       # turn 1: safe_hang_drop_R fails -> nudges c=3->2
        s_r1_c2,       # post turn 1: dx=-14, still failed:did_not_drop -> masked on (1, 1)
        s_r1_c2,       # turn 2: climb_ledge_L -> moves to (1, 0)
        s_r0_c3,       # post turn 2: intra-room row change r=1 -> r=0 (must NOT clear blocked_actions)
        s_r0_c3,       # turn 3: safe_hang_drop_R on (1, 0) -> drops back to (1, 1)
        s_r1_c3_back,  # post turn 3: intra-room row bounce r=0 -> r=1 (must NOT clear blocked_actions)
        s_r1_c3_back,  # turn 4: safe_hang_drop_R MUST STILL BE MASKED on (1, 1); walks left -> rm2
        s_rm2_c9,      # post turn 4: entered rm2 -> clears blocked_actions
        s_rm2_c9,      # turn 5: clears level
        _sample_state(level=2, room=5),
    ]
    bridge.send_skill.side_effect = [
        {"status": "failed", "reason": "did_not_drop"},
        {"status": "ok", "reason": "climbed"},
        {"status": "ok", "reason": "dropped"},
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "room_changed"},
    ]

    summary = run_decisions_loop(bridge, policy, max_turns=5)
    self.assertTrue(summary["cleared"])
    turn4_criteria = mock_client.decisions.create.call_args_list[3].kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("safe_hang_drop_R", turn4_criteria)
    self.assertIn("walk_left", turn4_criteria)

  def test_decide_open_timed_gate_commits_direction_unless_guard_or_all_blocked(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={"action": {"choice": "walk_left", "confidence": 0.95, "probabilities": {"walk_left": 0.95}}}
    )
    policy = DecisionsPolicy(client=mock_client)
    s_left = _sample_state(
        room=8,
        col=4,
        row=0,
        have_sword=0,
        grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"],
    )
    s_left["room_links"] = {"left": 7, "right": 6, "up": 0, "down": 0}
    s_left["left_edge_col"] = "OWW"
    policy.decide(s_left, {6, 8}, [], guard_rooms=[])
    c_left = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    for opp in ("walk_right", "climb_ledge_R", "running_jump_R", "standing_jump_R", "step_to_edge_R"):
      self.assertNotIn(opp, c_left)
    self.assertIn("walk_left", c_left)

    # Mirror: right_edge_col contains 'O' -> masks left-side opposite actions.
    s_right = _sample_state(
        room=8,
        col=4,
        row=0,
        have_sword=0,
        grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"],
    )
    s_right["room_links"] = {"left": 6, "right": 9, "up": 0, "down": 0}
    s_right["right_edge_col"] = "OWW"
    policy.decide(s_right, {6, 8}, [], guard_rooms=[])
    c_right = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    for opp in ("walk_left", "climb_ledge_L", "running_jump_L", "standing_jump_L", "step_to_edge_L"):
      self.assertNotIn(opp, c_right)
    self.assertIn("walk_right", c_right)

    # Unarmed guard room behind left 'O' -> does NOT force left / mask right.
    policy.decide(s_left, {6, 8}, [], guard_rooms=[7])
    c_guard = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertIn("walk_right", c_guard)

    # Armed (have_sword=1) with guard room -> commits left and masks right.
    s_left_armed = {**s_left, "have_sword": 1}
    policy.decide(s_left_armed, {6, 8}, [], guard_rooms=[7])
    c_armed = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("walk_right", c_armed)

    # If all left-side actions are blocked, opposite right-side actions stay available.
    all_left = {
        "walk_left", "step_to_edge_L", "climb_ledge_L",
        "running_jump_L", "standing_jump_L", "safe_hang_drop_L",
    }
    policy.decide(s_left, {6, 8}, [], extra_blocked=all_left)
    c_unblocked = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertIn("walk_right", c_unblocked)

  def test_decide_and_loop_ping_pong_breaker_masks_back_walk_for_4_turns_and_resets(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.return_value = SimpleNamespace(
        answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}
    )
    policy = DecisionsPolicy(client=mock_client)
    s_rm6 = _sample_state(
        room=6, col=4, row=0, grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"]
    )
    s_rm6["room_links"] = {"left": 8, "right": 1, "up": 0, "down": 0}
    s_rm8 = _sample_state(
        room=8, col=5, row=0, grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"]
    )
    s_rm8["room_links"] = {"left": 7, "right": 6, "up": 0, "down": 0}

    # Direct decide() check: [8, 6, 8, 6] masks walk_left (into rm8), keeps walk_right.
    policy.decide(s_rm6, {1, 6, 8}, [], room_trace=[8, 6, 8, 6])
    c_pp = mock_client.decisions.create.call_args.kwargs["questions"]["action"]["criteria"]
    self.assertNotIn("walk_left", c_pp)
    self.assertIn("walk_right", c_pp)

    # Full loop check: rm1 -> rm6 (new) -> rm8 (new) -> rm6 -> rm8 -> rm6 triggers 4-turn mask,
    # then unmasks on the 5th turn in rm6.
    s_rm1 = _sample_state(room=1, col=4, row=0, grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"])
    s_rm1["room_links"] = {"left": 6, "right": 0, "up": 0, "down": 0}
    s_rm6_c4 = _sample_state(room=6, col=4, row=0, grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"])
    s_rm6_c4["room_links"] = {"left": 8, "right": 1, "up": 0, "down": 0}
    s_rm6_c5 = _sample_state(room=6, col=5, row=0, grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"])
    s_rm6_c5["room_links"] = {"left": 8, "right": 1, "up": 0, "down": 0}

    mock_client.decisions.create.reset_mock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),   # T1: rm1->rm6
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),   # T2: rm6->rm8
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}), # T3: rm8->rm6
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),   # T4: rm6->rm8
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}), # T5: rm8->rm6
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}), # T6: rm6 (pp #1)
        SimpleNamespace(answers={"action": {"choice": "step_to_edge_R", "confidence": 0.9, "probabilities": {"step_to_edge_R": 0.9}}}), # T7: rm6 (pp #2)
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}), # T8: rm6 (pp #3)
        SimpleNamespace(answers={"action": {"choice": "step_to_edge_R", "confidence": 0.9, "probabilities": {"step_to_edge_R": 0.9}}}), # T9: rm6 (pp #4)
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),   # T10: rm6 (unmasked!)
    ]
    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_rm1,                                  # init
        s_rm1, s_rm6_c4,                        # T1: rm1 -> rm6 (new)
        s_rm6_c4, s_rm8,                        # T2: rm6 -> rm8 (new)
        s_rm8, s_rm6_c4,                        # T3: rm8 -> rm6
        s_rm6_c4, s_rm8,                        # T4: rm6 -> rm8
        s_rm8, s_rm6_c4,                        # T5: rm8 -> rm6
        s_rm6_c4, s_rm6_c5,                     # T6: pp turn 1
        s_rm6_c5, s_rm6_c4,                     # T7: pp turn 2
        s_rm6_c4, s_rm6_c5,                     # T8: pp turn 3
        s_rm6_c5, s_rm6_c4,                     # T9: pp turn 4
        s_rm6_c4, _sample_state(level=2, room=5),  # T10: unmasked -> clear
    ]
    bridge.send_skill.side_effect = [
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "room_changed"},
        {"status": "ok", "reason": "moved"},
        {"status": "ok", "reason": "moved"},
        {"status": "ok", "reason": "moved"},
        {"status": "ok", "reason": "moved"},
        {"status": "reached", "reason": "room_changed"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=10)
    self.assertTrue(summary["cleared"])
    calls = mock_client.decisions.create.call_args_list
    for idx in (5, 6, 7, 8):  # Turns 6..9: walk_left masked in rm6
      self.assertNotIn("walk_left", calls[idx].kwargs["questions"]["action"]["criteria"])
    # Turn 10 (5th turn after trigger): walk_left unmasked again.
    self.assertIn("walk_left", calls[9].kwargs["questions"]["action"]["criteria"])

  def test_run_decisions_loop_ping_pong_resets_on_sword_pickup(self) -> None:
    mock_client = mock.MagicMock()
    mock_client.decisions.create.side_effect = [
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),   # T1: rm1->rm6
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),   # T2: rm6->rm8
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}), # T3: rm8->rm6
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),   # T4: rm6->rm8
        SimpleNamespace(answers={"action": {"choice": "pickup_sword", "confidence": 0.95, "probabilities": {"pickup_sword": 0.95}}}), # T5: rm8 pickup
        SimpleNamespace(answers={"action": {"choice": "walk_right", "confidence": 0.9, "probabilities": {"walk_right": 0.9}}}), # T6: rm8->rm6
        SimpleNamespace(answers={"action": {"choice": "walk_left", "confidence": 0.9, "probabilities": {"walk_left": 0.9}}}),   # T7: rm6->clear
    ]
    policy = DecisionsPolicy(client=mock_client)
    s_rm1 = _sample_state(room=1, col=4, row=0, have_sword=0, grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"])
    s_rm1["room_links"] = {"left": 6, "right": 0, "up": 0, "down": 0}
    s_rm6 = _sample_state(room=6, col=4, row=0, have_sword=0, grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"])
    s_rm6["room_links"] = {"left": 8, "right": 1, "up": 0, "down": 0}
    s_rm8_nosword = _sample_state(room=8, col=5, row=0, have_sword=0, grid=["..S.......", "WWWWWWWWWW", "WWWWWWWWWW"])
    s_rm8_nosword["room_links"] = {"left": 0, "right": 6, "up": 0, "down": 0}
    s_rm8_sword = _sample_state(room=8, col=2, row=0, have_sword=1, grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"])
    s_rm8_sword["room_links"] = {"left": 0, "right": 6, "up": 0, "down": 0}
    s_rm6_sword = _sample_state(room=6, col=4, row=0, have_sword=1, grid=["..........", "WWWWWWWWWW", "WWWWWWWWWW"])
    s_rm6_sword["room_links"] = {"left": 8, "right": 1, "up": 0, "down": 0}

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s_rm1,                                  # init
        s_rm1, s_rm6,                           # T1: rm1 -> rm6
        s_rm6, s_rm8_nosword,                   # T2: rm6 -> rm8
        s_rm8_nosword, s_rm6,                   # T3: rm8 -> rm6
        s_rm6, s_rm8_nosword,                   # T4: rm6 -> rm8
        s_rm8_nosword, s_rm8_sword,             # T5: pickup_sword -> have_sword=1
        s_rm8_sword, s_rm6_sword,               # T6: rm8 -> rm6
        s_rm6_sword, _sample_state(level=2, room=5, have_sword=1),  # T7: walk_left must remain unmasked
    ]
    bridge.send_skill.side_effect = [
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "reached"},      # pickup_sword walk_to
        {"status": "reached", "reason": "room_changed"},
        {"status": "reached", "reason": "room_changed"},
    ]
    summary = run_decisions_loop(bridge, policy, max_turns=7)
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["have_sword_end"], 1)
    t7_criteria = mock_client.decisions.create.call_args_list[6].kwargs["questions"]["action"]["criteria"]
    self.assertIn("walk_left", t7_criteria)

  def test_execute_action_never_sheathes_in_front_of_live_same_row_guard(self) -> None:
    bridge = mock.MagicMock()
    bridge.send_skill.return_value = {"status": "reached", "reason": "room_changed"}
    state = _sample_state(room=4, col=1, row=1, have_sword=1)
    state["kid"]["sword"] = 2
    state["guard"] = {"room": 4, "col": 3, "row": 1, "x": 110, "hp": 3, "alive": True}
    execute_action(bridge, "walk_left", state)
    bridge.send_macro.assert_not_called()


if __name__ == "__main__":
  absltest.main()
