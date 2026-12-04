"""Deterministic unit tests for pop_agent.hybrid_agent."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from pop_agent.agy_sdk_strategist import AgySdkStrategist
from pop_agent.hybrid_agent import DEFAULT_S2_CONF_THRESHOLD
from pop_agent.hybrid_agent import LessonsNotebook
from pop_agent.hybrid_agent import MAX_LESSONS
from pop_agent.hybrid_agent import MAX_LESSON_CHARS
from pop_agent.hybrid_agent import reflect_on_failure
from pop_agent.hybrid_agent import run_hybrid_episode
from pop_agent.hybrid_agent import should_invoke_system2
from pop_agent.hybrid_agent import simulate_hybrid_known_map


def _state(
    room: int = 1,
    col: int = 4,
    row: int = 1,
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
) -> dict[str, object]:
  """Builds a minimal synthetic SDLPoP ``/state`` payload for unit tests."""
  g = grid or ["WWWWWWWWWW", "..........", "WWWWWWWWWW"]
  return {
      "ok": True,
      "level": level,
      "drawn_room": room,
      "have_sword": have_sword,
      "hitp_curr": 3,
      "hitp_max": 3,
      "kid": {
          "room": room,
          "col": col,
          "row": row,
          "x": 58 + col * 14,
          "y": 118,
          "dir": "R",
          "alive": alive,
          "sword": sword_drawn,
      },
      "guard": guard or {"room": 0, "col": 0, "row": 0, "x": 0, "hp": 0, "alive": False},
      "room_links": links or {"left": 0, "right": 0, "up": 0, "down": 0},
      "left_edge_col": left_edge_col,
      "right_edge_col": right_edge_col,
      "above_bottom_row": "",
      "below_top_row": "",
      "grid": g,
      "grid_overlay": g,
      "gates": gates or [],
  }


class _FakeResponse:
  """Minimal async chat response stub matching ``google.antigravity``."""

  def __init__(self, payload: str) -> None:
    self._payload = payload

  async def text(self) -> str:
    return self._payload


class _FakeAgent:
  """Minimal async context-managed Agent stub tracking session persistence."""

  def __init__(self, replies: list[str]) -> None:
    self._replies = list(replies)
    self.prompts: list[str] = []
    self.enter_count = 0
    self.exit_count = 0

  async def __aenter__(self) -> "_FakeAgent":
    self.enter_count += 1
    return self

  async def __aexit__(self, *exc: Any) -> None:
    self.exit_count += 1

  async def chat(self, prompt: str) -> _FakeResponse:
    self.prompts.append(prompt)
    reply = self._replies.pop(0) if self._replies else "{}"
    return _FakeResponse(reply)


class HybridAgentTest(parameterized.TestCase):
  """Tests for System 1 + System 2 trigger logic and closed-loop orchestration."""

  @parameterized.named_parameters(
      dict(
          testcase_name="routine_high_conf",
          kwargs=dict(s1_confidence=0.92),
          expected=(False, None),
      ),
      dict(
          testcase_name="low_conf",
          kwargs=dict(s1_confidence=0.61),
          expected=(True, "low_conf"),
      ),
      dict(
          testcase_name="boundary_at_threshold_is_routine",
          kwargs=dict(s1_confidence=DEFAULT_S2_CONF_THRESHOLD),
          expected=(False, None),
      ),
      dict(
          testcase_name="loop_ping_pong",
          kwargs=dict(s1_confidence=0.95, pp_t=2),
          expected=(True, "loop_or_stall"),
      ),
      dict(
          testcase_name="stall_rm_turns",
          kwargs=dict(s1_confidence=0.95, rm_t=6),
          expected=(True, "loop_or_stall"),
      ),
      dict(
          testcase_name="loop_edge_visits",
          kwargs=dict(s1_confidence=0.95, max_edge_visits=2),
          expected=(True, "loop_or_stall"),
      ),
      dict(
          testcase_name="milestone_sword_pickup",
          kwargs=dict(s1_confidence=0.95, sword_just_picked_up=True),
          expected=(True, "milestone"),
      ),
      dict(
          testcase_name="milestone_new_exit",
          kwargs=dict(s1_confidence=0.95, new_exit_discovered=True),
          expected=(True, "milestone"),
      ),
      dict(
          testcase_name="milestone_closed_gate_and_switch",
          kwargs=dict(s1_confidence=0.95, closed_gate_switch_discovered=True),
          expected=(True, "milestone"),
      ),
  )
  def test_should_invoke_system2(
      self, kwargs: dict[str, Any], expected: tuple[bool, str | None]
  ) -> None:
    self.assertEqual(should_invoke_system2(**kwargs), expected)

  def test_run_hybrid_episode_routine_s1_then_s2_override_and_directive(
      self,
  ) -> None:
    # Each room has >=2 non-u-turn options so System 1 runs every turn:
    # rm1 (left->rm4, right->rm2): routine high-conf S1 chooses GO_RIGHT -> rm2
    # rm2 (left->rm1 [masked], right->rm3, button B): low-conf S1 guesses
    #     PRESS_BUTTON (0.55), S2 wakes and overrides to GO_RIGHT -> rm3 + directive.
    # rm3 (left->rm2 [masked], right->rm5, button B): S1 sees S2_DIRECTIVE in
    #     prompt, high-conf GO_RIGHT -> rm5.
    # rm5 (left->rm3 [masked], right->rm8, exit_door open): S2 wakes on
    #     milestone (new exit door) and picks ENTER_EXIT_DOOR -> level=2!
    grid_with_btn = ["WWWWWWWWWW", ".B........", "WWWWWWWWWW"]
    s1_rm1 = _state(room=1, col=5, row=1, have_sword=1, links={"left": 4, "right": 2})
    s2_rm2 = _state(
        room=2,
        col=1,
        row=1,
        have_sword=1,
        grid=grid_with_btn,
        links={"left": 1, "right": 3},
    )
    s3_rm3 = _state(
        room=3,
        col=1,
        row=1,
        have_sword=1,
        grid=grid_with_btn,
        links={"left": 2, "right": 5},
    )
    s5_rm5 = _state(
        room=5,
        col=2,
        row=1,
        have_sword=1,
        links={"left": 3, "right": 8},
        gates=[{"row": 1, "col": 6, "type": "exit_door", "is_open": True}],
        grid=["WWWWWWWWWW", "......E...", "WWWWWWWWWW"],
    )
    s5_clear = _state(room=5, col=6, row=1, level=2, have_sword=1)

    bridge = mock.MagicMock()
    bridge.base_url = "http://mock-pi:8765"
    bridge.get_state.side_effect = [
        s1_rm1,
        s2_rm2, s2_rm2,
        s3_rm3, s3_rm3,
        s5_rm5, s5_rm5,
        s5_clear,
    ]
    bridge.send_skill.return_value = {
        "status": "ok",
        "reason": "moved",
        "room_changed": True,
    }

    s1_prompts: list[str] = []

    def _s1_create(**kwargs: Any) -> SimpleNamespace:
      prompt = str(kwargs["input"])
      s1_prompts.append(prompt)
      if "room=1 " in prompt:
        return SimpleNamespace(
            answers={
                "goal": SimpleNamespace(
                    choice="GO_RIGHT",
                    confidence=0.93,
                    probabilities={"GO_RIGHT": 0.93, "GO_LEFT": 0.07},
                )
            }
        )
      if "room=2 " in prompt:
        return SimpleNamespace(
            answers={
                "goal": SimpleNamespace(
                    choice="PRESS_BUTTON",
                    confidence=0.55,
                    probabilities={"PRESS_BUTTON": 0.55, "GO_RIGHT": 0.45},
                )
            }
        )
      if "room=3 " in prompt:
        return SimpleNamespace(
            answers={
                "goal": SimpleNamespace(
                    choice="GO_RIGHT",
                    confidence=0.91,
                    probabilities={"GO_RIGHT": 0.91, "PRESS_BUTTON": 0.09},
                )
            }
        )
      return SimpleNamespace(
          answers={
              "goal": SimpleNamespace(
                  choice="ENTER_EXIT_DOOR",
                  confidence=0.88,
                  probabilities={"ENTER_EXIT_DOOR": 0.88, "GO_RIGHT": 0.12},
              )
          }
      )

    s1_client = mock.MagicMock()
    s1_client.decisions.create.side_effect = _s1_create

    fake_agent = _FakeAgent([
        '{"goal": "GO_RIGHT", "reasoning": "Advance east toward rm3"}',
        '{"goal": "ENTER_EXIT_DOOR", "reasoning": "Open exit door is right here"}',
    ])
    fake_rec = mock.MagicMock()
    fake_rec.__enter__.return_value = fake_rec
    fake_rec.__exit__.return_value = None

    with (
        tempfile.TemporaryDirectory() as td,
        mock.patch("pop_agent.hybrid_agent.time.sleep"),
        mock.patch("pop_agent.simple_agent.time.sleep"),
        mock.patch(
            "pop_agent.hybrid_agent.BackgroundFrameRecorder",
            return_value=fake_rec,
        ),
        mock.patch("pop_agent.hybrid_agent.finalize_video"),
    ):
      summary = run_hybrid_episode(
          bridge=bridge,
          client=s1_client,
          max_steps=15,
          video_out=Path(td) / "out.webm",
          strategist_factory=lambda: AgySdkStrategist(
              api_key="test-key", agent_factory=lambda _: fake_agent
          ),
      )

    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["deaths"], 0)
    self.assertEqual(summary["motor_steps"], 4)
    self.assertEqual(summary["s1_calls"], 4)
    self.assertEqual(summary["s2_calls"], 2)
    self.assertEqual(
        summary["s2_triggers"],
        {"low_conf": 1, "loop_or_stall": 0, "milestone": 1},
    )
    # Single persistent session used for all System 2 wakeups.
    self.assertEqual(fake_agent.enter_count, 1)
    self.assertEqual(fake_agent.exit_count, 1)
    self.assertLen(fake_agent.prompts, 2)
    # System 2 prompt includes discovered graph + S1 probabilities + legal goals.
    self.assertIn("discovered_graph:", fake_agent.prompts[0])
    self.assertIn("PRESS_BUTTON=0.550", fake_agent.prompts[0])
    self.assertIn("legal_goals=", fake_agent.prompts[0])
    # Subsequent System 1 prompt (rm3) received System 2's directive.
    self.assertIn("S2_DIRECTIVE: GO_RIGHT", s1_prompts[2])
    # HUD shows S1: on routine turns and S2: when System 2 overrides.
    hud_calls = [call.args[0] for call in fake_rec.set_hud.call_args_list]
    self.assertEqual(
        hud_calls,
        [
            "S1: GO RIGHT",
            "S2: GO RIGHT",
            "S1: GO RIGHT",
            "S2: ENTER EXIT DOOR",
        ],
    )

  def test_run_hybrid_episode_wakes_system2_on_loop_and_gate_switch_milestone(
      self,
  ) -> None:
    # 3-room cycle: rm1 -> rm2 -> rm4 -> rm1. On the 3rd visit to rm1,
    # edge_visits[(1, 1, "left")] == 2 -> loop_or_stall wakes S2 (with
    # GO_RIGHT and PRESS_BUTTON still available), picking GO_RIGHT -> rm3
    # (new room with closed gate + switch -> milestone).
    s1_rm1 = _state(
        room=1,
        col=5,
        row=1,
        have_sword=1,
        grid=["WWWWWWWWWW", ".B........", "WWWWWWWWWW"],
        links={"left": 2, "right": 3},
    )
    s2_rm2 = _state(
        room=2,
        col=1,
        row=1,
        have_sword=1,
        grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        links={"left": 1, "right": 4},
    )
    s4_rm4 = _state(
        room=4,
        col=1,
        row=1,
        have_sword=1,
        links={"left": 1, "right": 98},
    )
    s3_rm3_closed = _state(
        room=3,
        col=2,
        row=1,
        have_sword=1,
        links={"left": 1, "right": 97},
        grid=["WWWWWWWWWW", ".B....E...", "WWWWWWWWWW"],
        gates=[
            {"row": 0, "col": 9, "type": "gate", "is_open": False},
            {"row": 1, "col": 6, "type": "exit_door", "is_open": False},
        ],
        right_edge_col="G.W",
    )
    s3_rm3_open = _state(
        room=3,
        col=1,
        row=1,
        have_sword=1,
        links={"left": 1},
        grid=["WWWWWWWWWW", ".B....E...", "WWWWWWWWWW"],
        gates=[
            {"row": 1, "col": 9, "type": "gate", "is_open": True},
            {"row": 1, "col": 6, "type": "exit_door", "is_open": True},
        ],
        right_edge_col="WOW",
    )
    s3_clear = _state(room=3, col=6, row=1, level=2, have_sword=1)

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s1_rm1,
        s2_rm2, s2_rm2,   # rm1 -> rm2 (new)
        s4_rm4, s4_rm4,   # rm2 -> rm4 (new, clears edge_visits)
        s1_rm1, s1_rm1,   # rm4 -> rm1 [(4,1,left)=1]
        s2_rm2, s2_rm2,   # rm1 -> rm2 [(1,1,left)=1]
        s4_rm4, s4_rm4,   # rm2 -> rm4 [(2,1,right)=1]
        s1_rm1, s1_rm1,   # rm4 -> rm1 [(4,1,left)=2]
        s2_rm2, s2_rm2,   # rm1 -> rm2 [(1,1,left)=2]
        s4_rm4, s4_rm4,   # rm2 -> rm4 [(2,1,right)=2]
        s1_rm1, s1_rm1,   # rm4 -> rm1 (now (1,1,left)==2 -> loop_or_stall!)
        s3_rm3_closed, s3_rm3_closed,  # rm1 -> rm3 (closed gate + switch -> milestone!)
        s3_rm3_open, s3_rm3_open,      # PRESS_BUTTON -> exit opens
        s3_clear,
    ]
    bridge.send_skill.return_value = {
        "status": "ok",
        "reason": "ok",
        "room_changed": True,
    }

    def _loop_s1(**kwargs: Any) -> SimpleNamespace:
      prompt = str(kwargs["input"])
      criteria = kwargs["questions"]["goal"]["criteria"]
      if "room=1 " in prompt and "GO_LEFT" in criteria:
        choice = "GO_LEFT"
      elif "room=2 " in prompt and "GO_RIGHT" in criteria:
        choice = "GO_RIGHT"
      elif "room=4 " in prompt and "GO_LEFT" in criteria:
        choice = "GO_LEFT"
      else:
        choice = next(iter(criteria))
      return SimpleNamespace(
          answers={
              "goal": SimpleNamespace(
                  choice=choice, confidence=0.92, probabilities={choice: 0.92}
              )
          }
      )

    s1_client = mock.MagicMock()
    s1_client.decisions.create.side_effect = _loop_s1
    fake_agent = _FakeAgent([
        '{"goal": "GO_RIGHT", "reasoning": "Break 3-room cycle via rm3"}',
        '{"goal": "PRESS_BUTTON", "reasoning": "Open gate and exit door in rm3"}',
    ])

    with (
        mock.patch("pop_agent.hybrid_agent.time.sleep"),
        mock.patch("pop_agent.simple_agent.time.sleep"),
    ):
      summary = run_hybrid_episode(
          bridge=bridge,
          client=s1_client,
          max_steps=16,
          strategist_factory=lambda: AgySdkStrategist(
              api_key="test-key", agent_factory=lambda _: fake_agent
          ),
      )

    self.assertTrue(summary["cleared"])
    self.assertGreaterEqual(summary["s2_triggers"]["loop_or_stall"], 1)
    self.assertGreaterEqual(summary["s2_triggers"]["milestone"], 1)
    self.assertEqual(summary["s2_calls"], 2)

  def test_simulate_hybrid_known_map_offline_mocked(self) -> None:
    map_data = {
        "rooms": {
            "5": {
                "deaths": 0,
                "guard_alive": False,
                "had_guard": False,
                "grid": ["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
                "room_links": {"left": 4, "right": 0, "up": 0, "down": 0},
                "above_bottom_row": "",
                "below_top_row": "",
                "left_edge_col": "",
                "right_edge_col": "",
                "exit_doors": [[1, 2, False]],
                "non_exit_gates": [],
                "swords": [],
                "had_sword": [],
                "buttons": [],
            },
            "4": {
                "deaths": 0,
                "guard_alive": True,
                "had_guard": True,
                "grid": ["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
                "room_links": {"left": 9, "right": 5, "up": 0, "down": 10},
                "above_bottom_row": "",
                "below_top_row": "",
                "left_edge_col": "",
                "right_edge_col": "",
                "exit_doors": [],
                "non_exit_gates": [],
                "swords": [],
                "had_sword": [],
                "buttons": [],
            },
            "10": {
                "deaths": 0,
                "guard_alive": False,
                "had_guard": False,
                "grid": ["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
                "room_links": {"left": 0, "right": 0, "up": 4, "down": 0},
                "above_bottom_row": "",
                "below_top_row": "",
                "left_edge_col": "",
                "right_edge_col": "",
                "exit_doors": [],
                "non_exit_gates": [],
                "swords": [],
                "had_sword": [],
                "buttons": [],
            },
            "9": {
                "deaths": 0,
                "guard_alive": False,
                "had_guard": False,
                "grid": ["WWWWWWWWWW", ".B........", "WWWWWWWWWW"],
                "room_links": {"left": 0, "right": 23, "up": 0, "down": 0},
                "above_bottom_row": "",
                "below_top_row": "",
                "left_edge_col": "",
                "right_edge_col": "",
                "exit_doors": [],
                "non_exit_gates": [],
                "swords": [],
                "had_sword": [],
                "buttons": [[1, 1]],
            },
            "23": {
                "deaths": 0,
                "guard_alive": False,
                "had_guard": False,
                "grid": ["WWWWWWWWWW", "...E......", "WWWWWWWWWW"],
                "room_links": {"left": 9, "right": 24, "up": 0, "down": 0},
                "above_bottom_row": "",
                "below_top_row": "",
                "left_edge_col": "",
                "right_edge_col": "",
                "exit_doors": [[1, 3, False]],
                "non_exit_gates": [],
                "swords": [],
                "had_sword": [],
                "buttons": [],
            },
            "24": {
                "deaths": 0,
                "guard_alive": False,
                "had_guard": False,
                "grid": ["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
                "room_links": {"left": 23, "right": 0, "up": 0, "down": 0},
                "above_bottom_row": "",
                "below_top_row": "",
                "left_edge_col": "",
                "right_edge_col": "",
                "exit_doors": [],
                "non_exit_gates": [],
                "swords": [],
                "had_sword": [],
                "buttons": [],
            },
        }
    }

    def _sim_s1(**kwargs: Any) -> SimpleNamespace:
      prompt = str(kwargs["input"])
      criteria = kwargs["questions"]["goal"]["criteria"]
      if "room=4 " in prompt:
        return SimpleNamespace(
            answers={
                "goal": SimpleNamespace(
                    choice="GO_DOWN",
                    confidence=0.60,
                    probabilities={"GO_DOWN": 0.60, "GO_LEFT": 0.40},
                )
            }
        )
      if "PRESS_BUTTON" in criteria:
        ch = "PRESS_BUTTON"
      elif "ENTER_EXIT_DOOR" in criteria:
        ch = "ENTER_EXIT_DOOR"
      else:
        ch = next(iter(criteria))
      return SimpleNamespace(
          answers={
              "goal": SimpleNamespace(
                  choice=ch, confidence=0.95, probabilities={ch: 0.95}
              )
          }
      )

    s1_client = mock.MagicMock()
    s1_client.decisions.create.side_effect = _sim_s1
    fake_agent = _FakeAgent([
        '{"goal": "GO_LEFT", "reasoning": "Avoid dead-end rm10, head to rm9"}',
        '{"goal": "ENTER_EXIT_DOOR", "reasoning": "Exit door in rm23 is open"}',
    ])
    with tempfile.TemporaryDirectory() as td:
      mp = Path(td) / "lvl.json"
      mp.write_text(json.dumps(map_data), encoding="utf-8")
      res = simulate_hybrid_known_map(
          map_path=mp,
          start_room=5,
          start_have_sword=1,
          max_moves=20,
          s1_client=s1_client,
          strategist_factory=lambda: AgySdkStrategist(
              api_key="test-key", agent_factory=lambda _: fake_agent
          ),
      )

    self.assertTrue(res["cleared"])
    self.assertEqual(res["loops"], 0)
    self.assertEqual(res["s2_calls"], 2)
    self.assertEqual(res["s2_triggers"]["low_conf"], 1)
    self.assertEqual(res["s2_triggers"]["milestone"], 1)

  def test_lessons_notebook_persistence_dedup_and_cap(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      lp = Path(td) / "level_3_lessons.json"
      nb = LessonsNotebook(path=lp)
      self.assertTrue(nb.add(3, 5, "death", "Jump the spike pit in rm5."))
      # Case/whitespace duplicate should be rejected.
      self.assertFalse(nb.add(3, 5, "death", "  jump  the spike pit in rm5. "))
      for i in range(1, 15):
        nb.add(3, i, "loop_or_stall", f"Unique lesson number {i} for rm{i}.")

      reloaded = LessonsNotebook.load(lp)
      lessons = reloaded.for_level(3)
      self.assertLen(lessons, MAX_LESSONS)
      # Oldest lessons evicted; latest 12 retained.
      self.assertEqual(lessons[0]["room"], 3)
      self.assertEqual(lessons[-1]["room"], 14)
      self.assertEqual(
          sorted(lessons[-1].keys()), ["lesson", "room", "trigger"]
      )

  def test_reflect_on_failure_caps_one_sentence_under_120_chars(self) -> None:
    long_reply = (
        '{"lesson": "Avoid stepping off the left ledge in rm5 without checking '
        "for floor tiles below because it drops straight onto fatal spikes and "
        'restarts the level. Second sentence should be dropped."}'
    )
    fake_agent = _FakeAgent([long_reply])

    async def _run() -> str:
      async with AgySdkStrategist(
          api_key="test-key", agent_factory=lambda _: fake_agent
      ) as strat:
        return reflect_on_failure(
            strat,
            level=3,
            room=5,
            recent_hist=["rm5 c2r1:GO_LEFT:walk_to->ok"],
            grid=["WWWWWWWWWW", ".P__......", "WWWWWWWWWW"],
            trigger="death",
        )

    import asyncio

    lesson = asyncio.run(_run())
    self.assertLessEqual(len(lesson), MAX_LESSON_CHARS)
    self.assertNotIn("Second sentence", lesson)
    self.assertIn("ledge in rm5", lesson)

  def test_death_triggers_reflection_injects_lessons_and_writes_telemetry(
      self,
  ) -> None:
    # Turn 1: rm1 (left->rm2, right->rm3) chooses GO_LEFT -> dies in rm2.
    # _recover invokes reflect_on_failure -> saves lesson for level 3.
    # Restart in rm1: S1 receives LESSONS in prompt; low_conf wakes S2 which
    # receives lessons_learned in prompt and picks GO_RIGHT -> rm3 -> clears!
    # Also verifies atomic telemetry_out JSON updates with zero leftover .tmp.
    s1_alive = _state(room=1, col=5, row=1, level=3, have_sword=1, links={"left": 2, "right": 3})
    s2_dead = _state(room=2, col=2, row=1, level=3, alive=False, have_sword=1, links={"left": 9, "right": 1})
    s3_exit = _state(
        room=3,
        col=2,
        row=1,
        level=3,
        have_sword=1,
        links={"left": 1, "right": 8},
        gates=[{"row": 1, "col": 6, "type": "exit_door", "is_open": True}],
        grid=["WWWWWWWWWW", "......E...", "WWWWWWWWWW"],
    )
    s3_clear = _state(room=3, col=6, row=1, level=4, have_sword=1)

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [
        s1_alive,
        s2_dead, s2_dead,   # step 1 lands in rm2 dead
        s1_alive,           # after restart_level inside _recover
        s3_exit, s3_exit,   # rm1 -> rm3
        s3_clear,           # enter exit door -> level 4 cleared!
    ]
    bridge.send_skill.return_value = {
        "status": "ok",
        "reason": "moved",
        "room_changed": True,
    }
    bridge.send_macro.return_value = {"status": "ok"}

    s1_prompts: list[str] = []

    def _s1_create(**kwargs: Any) -> SimpleNamespace:
      prompt = str(kwargs["input"])
      s1_prompts.append(prompt)
      if len(s1_prompts) == 1:
        return SimpleNamespace(
            answers={
                "goal": SimpleNamespace(
                    choice="GO_LEFT",
                    confidence=0.90,
                    probabilities={"GO_LEFT": 0.90, "GO_RIGHT": 0.10},
                )
            }
        )
      if len(s1_prompts) == 2:
        return SimpleNamespace(
            answers={
                "goal": SimpleNamespace(
                    choice="GO_LEFT",
                    confidence=0.52,
                    probabilities={"GO_LEFT": 0.52, "GO_RIGHT": 0.48},
                )
            }
        )
      return SimpleNamespace(
          answers={
              "goal": SimpleNamespace(
                  choice="ENTER_EXIT_DOOR",
                  confidence=0.94,
                  probabilities={"ENTER_EXIT_DOOR": 0.94, "GO_RIGHT": 0.06},
              )
          }
      )

    s1_client = mock.MagicMock()
    s1_client.decisions.create.side_effect = _s1_create
    fake_agent = _FakeAgent([
        '{"lesson": "Avoid rm2 left trap; go right toward rm3 after restart."}',
        '{"goal": "GO_RIGHT", "reasoning": "Apply lesson and head right to rm3"}',
        '{"goal": "ENTER_EXIT_DOOR", "reasoning": "Exit door in rm3 is open"}',
    ])

    with (
        tempfile.TemporaryDirectory() as td,
        mock.patch("pop_agent.hybrid_agent.time.sleep"),
        mock.patch("pop_agent.simple_agent.time.sleep"),
    ):
      lessons_file = Path(td) / "level_3_lessons.json"
      telemetry_file = Path(td) / "stream_state.json"
      summary = run_hybrid_episode(
          bridge=bridge,
          client=s1_client,
          max_steps=10,
          lessons_path=lessons_file,
          telemetry_out=telemetry_file,
          strategist_factory=lambda: AgySdkStrategist(
              api_key="test-key", agent_factory=lambda _: fake_agent
          ),
      )
      persisted_lessons = json.loads(lessons_file.read_text(encoding="utf-8"))
      stream_state = json.loads(telemetry_file.read_text(encoding="utf-8"))
      leftover_tmps = list(Path(td).glob("*.tmp"))

    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["deaths"], 1)
    self.assertEqual(summary["s2_reflections"], 1)
    self.assertEqual(leftover_tmps, [])

    # Lesson persisted to JSON and injected into both S1 and S2 prompts.
    lvl3_lessons = persisted_lessons["levels"]["3"]
    self.assertLen(lvl3_lessons, 1)
    self.assertEqual(lvl3_lessons[0]["room"], 2)
    self.assertEqual(lvl3_lessons[0]["trigger"], "death")
    self.assertIn("Avoid rm2 left trap", lvl3_lessons[0]["lesson"])
    self.assertIn("LESSONS: rm2:Avoid rm2 left trap", s1_prompts[1])
    self.assertIn("lessons_learned:", fake_agent.prompts[1])
    self.assertIn("Avoid rm2 left trap", fake_agent.prompts[1])

    # Telemetry sidecar contains full OBS/overlay snapshot.
    self.assertEqual(stream_state["level"], 4)
    self.assertEqual(stream_state["room"], 3)
    self.assertEqual(stream_state["hp"], 3)
    self.assertEqual(stream_state["hp_max"], 3)
    self.assertEqual(stream_state["have_sword"], 1)
    self.assertIn(stream_state["controller"], ("S1", "S2"))
    self.assertEqual(stream_state["goal"], "LEVEL_CLEARED")
    self.assertEqual(stream_state["deaths"], 1)
    self.assertEqual(stream_state["s1_calls"], 3)
    self.assertEqual(stream_state["s2_calls"], 2)
    self.assertIn("discovered_map", stream_state)
    self.assertIn("rooms", stream_state["discovered_map"])
    self.assertIsInstance(stream_state["lessons"], list)

  def test_stall_triggers_reflection_and_telemetry_captures_s2_controller(
      self,
  ) -> None:
    # Kid stays in rm1 for 6 turns (no-op walk_to), triggering rm_t >= 6
    # loop_or_stall -> S2 overrides goal + reflect_on_failure writes lesson.
    s1_stall = _state(
        room=1,
        col=5,
        row=1,
        level=3,
        have_sword=1,
        grid=["WWWWWWWWWW", ".B........", "WWWWWWWWWW"],
        links={"left": 2, "right": 3},
    )
    s3_clear = _state(room=3, col=6, row=1, level=4, have_sword=1)

    bridge = mock.MagicMock()
    # Repeated failed turns keep kid in rm1 until rm_t >= 6, triggering
    # loop_or_stall -> S2 overrides + reflect_on_failure logs exactly 1 lesson.
    bridge.get_state.side_effect = [s1_stall] * 12 + [s3_clear]
    bridge.send_skill.side_effect = [
        {"status": "failed:blocked", "reason": "blocked", "room_changed": False}
    ] * 10 + [{"status": "ok", "reason": "moved", "room_changed": True}]

    def _s1_stall(**kwargs: Any) -> SimpleNamespace:
      criteria = kwargs["questions"]["goal"]["criteria"]
      ch = "GO_LEFT" if "GO_LEFT" in criteria else next(iter(criteria))
      return SimpleNamespace(
          answers={
              "goal": SimpleNamespace(
                  choice=ch,
                  confidence=0.91,
                  probabilities={ch: 0.91},
              )
          }
      )

    s1_client = mock.MagicMock()
    s1_client.decisions.create.side_effect = _s1_stall
    fake_agent = _FakeAgent([
        '{"goal": "GO_RIGHT", "reasoning": "Stop stalling left; exit right to rm3"}',
        '{"lesson": "Exit rm1 via GO_RIGHT instead of pushing blocked left path."}',
    ])

    with (
        tempfile.TemporaryDirectory() as td,
        mock.patch("pop_agent.hybrid_agent.time.sleep"),
        mock.patch("pop_agent.simple_agent.time.sleep"),
    ):
      lessons_file = Path(td) / "level_3_lessons.json"
      telemetry_file = Path(td) / "stream_state.json"
      summary = run_hybrid_episode(
          bridge=bridge,
          client=s1_client,
          max_steps=15,
          lessons_path=lessons_file,
          telemetry_out=telemetry_file,
          strategist_factory=lambda: AgySdkStrategist(
              api_key="test-key", agent_factory=lambda _: fake_agent
          ),
      )
      persisted = json.loads(lessons_file.read_text(encoding="utf-8"))
      stream_state = json.loads(telemetry_file.read_text(encoding="utf-8"))

    self.assertTrue(summary["cleared"])
    self.assertGreaterEqual(summary["s2_triggers"]["loop_or_stall"], 1)
    self.assertEqual(summary["s2_reflections"], 1)
    self.assertEqual(
        persisted["levels"]["3"][0]["trigger"], "loop_or_stall"
    )
    self.assertIn("Exit rm1 via GO_RIGHT", persisted["levels"]["3"][0]["lesson"])
    self.assertEqual(stream_state["controller"], "S2")
    self.assertEqual(stream_state["goal"], "LEVEL_CLEARED")
    self.assertLen(stream_state["lessons"], 1)


if __name__ == "__main__":
  absltest.main()
