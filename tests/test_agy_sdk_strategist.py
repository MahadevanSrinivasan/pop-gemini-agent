"""Deterministic unit and simulation tests for pop_agent.agy_sdk_strategist."""

import json
from pathlib import Path
import tempfile
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from google.antigravity import AgentBehavior
from google.antigravity import LocalAgentConfig

from pop_agent.agy_sdk_strategist import AgySdkStrategist
from pop_agent.agy_sdk_strategist import GoalDecision
from pop_agent.agy_sdk_strategist import format_discovered_graph
from pop_agent.agy_sdk_strategist import simulate_known_map
from pop_agent.simple_agent import SimpleFogMap


class _FakeResponse:
  """Minimal async chat response stub matching ``google.antigravity``."""

  def __init__(self, payload: str) -> None:
    self._payload = payload

  async def text(self) -> str:
    return self._payload


class _FakeAgent:
  """Minimal async context-managed Agent stub recording prompts."""

  def __init__(self, replies: list[str]) -> None:
    self._replies = list(replies)
    self.prompts: list[str] = []
    self.entered = False
    self.exited = False

  async def __aenter__(self) -> "_FakeAgent":
    self.entered = True
    return self

  async def __aexit__(self, *exc: Any) -> None:
    self.exited = True

  async def chat(self, prompt: str) -> _FakeResponse:
    self.prompts.append(prompt)
    reply = self._replies.pop(0) if self._replies else "{}"
    return _FakeResponse(reply)


def _room(
    grid: list[str] | None = None,
    links: dict[str, int] | None = None,
    swords: list[list[int]] | None = None,
    buttons: list[list[int]] | None = None,
    exit_doors: list[list[Any]] | None = None,
    had_guard: bool = False,
) -> dict[str, Any]:
  """Builds a minimal ``SimpleFogMap`` room entry for offline tests."""
  return {
      "deaths": 0,
      "guard_alive": had_guard,
      "had_guard": had_guard,
      "grid": grid or ["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
      "room_links": links or {"left": 0, "right": 0, "up": 0, "down": 0},
      "above_bottom_row": "",
      "below_top_row": "",
      "left_edge_col": "",
      "right_edge_col": "",
      "exit_doors": exit_doors or [],
      "non_exit_gates": [],
      "swords": swords or [],
      "had_sword": swords or [],
      "buttons": buttons or [],
  }


class AgySdkStrategistTest(parameterized.TestCase):
  """Tests for ``AgySdkStrategist`` and ``simulate_known_map``."""

  def test_read_only_config_and_plan_route_parsing(self) -> None:
    captured_configs: list[LocalAgentConfig] = []
    plan_json = (
        "```json\n"
        '{"waypoints": ['
        '{"room": 1, "objective": "go_right", "note": "head to rm2"},'
        '{"room": 999, "objective": "GO_LEFT", "note": "hallucinated room"},'
        '{"room": 2, "objective": "ENTER_EXIT_DOOR", "note": "finish"}'
        '], "summary": "Go rm1 -> rm2."}\n```'
    )
    fake_agent = _FakeAgent([plan_json])

    def factory(cfg: LocalAgentConfig) -> _FakeAgent:
      captured_configs.append(cfg)
      return fake_agent

    fog = SimpleFogMap()
    fog.rooms = {
        1: _room(links={"right": 2}),
        2: _room(links={"left": 1}, exit_doors=[[1, 4, False]]),
    }

    async def run() -> dict[str, Any]:
      async with AgySdkStrategist(
          model="gemini-3.1-flash-lite", api_key="test-key", agent_factory=factory
      ) as strat:
        return await strat.plan_route(fog, start_room=1, have_sword=0)

    import asyncio

    plan = asyncio.run(run())
    self.assertLen(captured_configs, 1)
    caps = captured_configs[0].capabilities
    self.assertIsNotNone(caps)
    self.assertFalse(caps.enable_subagents)
    self.assertEqual(caps.enabled_tools, [])
    self.assertEqual(caps.agent_behavior, AgentBehavior.MINIMAL)
    self.assertTrue(fake_agent.entered)
    self.assertTrue(fake_agent.exited)
    self.assertEqual(
        plan["waypoints"],
        [
            {"room": 1, "objective": "GO_RIGHT", "note": "head to rm2"},
            {"room": 2, "objective": "ENTER_EXIT_DOOR", "note": "finish"},
        ],
    )
    self.assertEqual(plan["summary"], "Go rm1 -> rm2.")

  @parameterized.named_parameters(
      dict(
          testcase_name="valid_json",
          reply='{"goal": "GO_RIGHT", "reasoning": "toward exit"}',
          expected_goal="GO_RIGHT",
          expected_fallback=False,
      ),
      dict(
          testcase_name="text_match_fallback",
          reply="I think PRESS_BUTTON is the right move here.",
          expected_goal="PRESS_BUTTON",
          expected_fallback=False,
      ),
      dict(
          testcase_name="invalid_garbage_fallback",
          reply="not-valid-anything",
          expected_goal="GO_LEFT",
          expected_fallback=True,
      ),
  )
  def test_choose_next_goal_parsing_and_fallback(
      self, reply: str, expected_goal: str, expected_fallback: bool
  ) -> None:
    fake_agent = _FakeAgent([reply, '{"goal": "GO_RIGHT", "reasoning": "r2"}'])

    async def run() -> tuple[GoalDecision, GoalDecision]:
      async with AgySdkStrategist(
          api_key="test-key", agent_factory=lambda _: fake_agent
      ) as strat:
        d1 = await strat.choose_next_goal(
            "rm2", {"GO_LEFT": "left", "GO_RIGHT": "right", "PRESS_BUTTON": "btn"}
        )
        d2 = await strat.choose_next_goal(
            "rm3", {"GO_LEFT": "left", "GO_RIGHT": "right"}
        )
        return d1, d2

    import asyncio

    d1, d2 = asyncio.run(run())
    self.assertEqual(d1.goal, expected_goal)
    self.assertEqual(d1.used_fallback, expected_fallback)
    self.assertEqual(d2.goal, "GO_RIGHT")
    # Same persistent agent instance handled both turns.
    self.assertLen(fake_agent.prompts, 2)

  def test_simulate_known_map_enforces_sword_guard_button_exit(self) -> None:
    map_data = {
        "rooms": {
            "1": _room(links={"left": 5, "right": 3}),
            "5": _room(links={"right": 1}, swords=[[1, 4]]),
            "3": _room(links={"left": 1, "right": 9}, had_guard=True),
            "9": _room(
                links={"left": 3},
                buttons=[[1, 2]],
                exit_doors=[[1, 5, False]],
            ),
        }
    }
    # Start rm=1, have_sword=0: rm3 guard is alive so GO_RIGHT is blocked until
    # sword is picked up in rm5.
    # Choices at decision points:
    # 1) plan_route
    # 2) rm1 unarmed -> GO_LEFT (only rm5; GO_RIGHT to guard rm3 is masked!)
    #    Wait: with GO_RIGHT masked, rm1 has 1 choice (GO_LEFT).
    # 3) rm5: PICKUP_SWORD + GO_RIGHT -> pick PICKUP_SWORD.
    # 4) rm5 (armed): 1 choice GO_RIGHT -> rm1.
    # 5) rm1 (armed): GO_LEFT / GO_RIGHT -> pick GO_RIGHT -> rm3.
    # 6) rm3 (guard alive, armed): 1 choice FIGHT_GUARD.
    # 7) rm3 (guard dead): GO_LEFT / GO_RIGHT -> pick GO_RIGHT -> rm9.
    # 8) rm9 (button unpressed): PRESS_BUTTON / GO_LEFT -> pick PRESS_BUTTON.
    # 9) rm9 (exit open): ENTER_EXIT_DOOR / GO_LEFT -> pick ENTER_EXIT_DOOR.
    replies = [
        '{"waypoints": [{"room": 5, "objective": "PICKUP_SWORD"}], "summary": "sword first"}',
        '{"goal": "PICKUP_SWORD", "reasoning": "need sword"}',
        '{"goal": "GO_RIGHT", "reasoning": "go fight guard"}',
        '{"goal": "GO_RIGHT", "reasoning": "proceed to exit"}',
        '{"goal": "PRESS_BUTTON", "reasoning": "open exit door"}',
        '{"goal": "ENTER_EXIT_DOOR", "reasoning": "clear level"}',
    ]
    fake_agent = _FakeAgent(replies)
    with tempfile.TemporaryDirectory() as td:
      mp = Path(td) / "synthetic_l1.json"
      mp.write_text(json.dumps(map_data), encoding="utf-8")
      res = simulate_known_map(
          mp,
          start_room=1,
          start_have_sword=0,
          max_moves=20,
          strategist_factory=lambda: AgySdkStrategist(
              api_key="test-key", agent_factory=lambda _: fake_agent
          ),
      )

    self.assertTrue(res["cleared"])
    self.assertEqual(res["loops"], 0)
    goals = [step["goal"] for step in res["trajectory"]]
    self.assertEqual(
        goals,
        [
            "GO_LEFT",
            "PICKUP_SWORD",
            "GO_RIGHT",
            "GO_RIGHT",
            "FIGHT_GUARD",
            "GO_RIGHT",
            "PRESS_BUTTON",
            "ENTER_EXIT_DOOR",
        ],
    )
    self.assertLess(goals.index("PICKUP_SWORD"), goals.index("FIGHT_GUARD"))
    self.assertLess(goals.index("PRESS_BUTTON"), goals.index("ENTER_EXIT_DOOR"))

  def test_format_discovered_graph_marks_dead_ends_and_shortest_paths(self) -> None:
    fog = SimpleFogMap()
    fog.rooms = {
        1: _room(links={"left": 5, "right": 3, "down": 10}),
        5: _room(links={"right": 1}, swords=[[1, 4]]),
        3: _room(links={"left": 1, "right": 9}, had_guard=True),
        9: _room(links={"left": 3}, buttons=[[1, 2]], exit_doors=[[1, 5, False]]),
        10: _room(links={}),
    }
    txt = format_discovered_graph(fog, start_room=1, have_sword=0)
    self.assertIn("rm10 [DEAD_END]: exits=[]", txt)
    self.assertIn("SWORD@rm5(1h via GO_LEFT: 5)", txt)
    self.assertNotIn("TARGET_EXIT@rm9", txt)  # Guard in rm3 blocks unarmed BFS.


if __name__ == "__main__":
  absltest.main()
