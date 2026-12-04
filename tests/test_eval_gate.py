"""Unit tests for headless/eval_gate.py and prove-before-promote RL gating."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time
from typing import Any
from unittest import mock

from absl.testing import absltest
import numpy as np

from headless import eval_gate
from headless.eval_gate import GateResult
from headless.eval_gate import evaluate_policy_gate
from headless.local_live_stream import LocalFrameBroker
from headless.local_live_stream import LocalPPOSimRunner
from headless.ppo_policy import ActorCriticPolicy


class _StubEnv:
  def __init__(self, *, render_enabled: bool = False) -> None:
    self.render_enabled = render_enabled

  def set_tick_callback(self, cb: Any) -> None:
    del cb

  def set_render_enabled(self, enabled: bool) -> None:
    self.render_enabled = enabled


class _StubBridge:
  def __init__(self, env: Any, start_level: int = 1, auto_advance_level: bool = True) -> None:
    del env, auto_advance_level
    self.current_level = start_level
    self.closed = False

  def advance_seconds(self, sec: float) -> None:
    del sec

  def reset(self, level: int = 1) -> dict[str, Any]:
    self.current_level = level
    return {"level": level}

  def close(self) -> None:
    self.closed = True


class _StubPolicy:
  def __init__(self, tag: str = "cand") -> None:
    self.tag = tag
    self.resets = 0

  def reset_memory(self) -> None:
    self.resets += 1


class EvalGateTest(absltest.TestCase):
  """Tests prove-before-promote evaluation gate pass/reject and cleanup."""

  def test_evaluate_policy_gate_passes_and_rejects_regressions(self) -> None:
    baseline = GateResult(
        passed=True,
        per_level={
            1: {"clear_rate": 1.0, "avg_deaths": 0.5, "avg_steps": 40.0, "avg_rooms": 5.0, "clears": 2.0, "runs": 2.0},
            2: {"clear_rate": 1.0, "avg_deaths": 0.5, "avg_steps": 50.0, "avg_rooms": 6.0, "clears": 2.0, "runs": 2.0},
        },
        overall_clear_rate=1.0,
        avg_deaths=0.5,
        avg_steps=45.0,
        elapsed_s=0.1,
        reason="passed all levels",
    )

    def _run_stub_gate(
        outcomes: dict[int, list[dict[str, Any]]],
        *,
        baseline_arg: GateResult | None = baseline,
        min_level_clear_rate: float = 0.66,
    ) -> GateResult:
      idx_by_lvl: dict[int, int] = {}

      def _fake_run_episode(bridge: _StubBridge, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        lvl = bridge.current_level
        i = idx_by_lvl.get(lvl, 0)
        idx_by_lvl[lvl] = i + 1
        return outcomes[lvl][i]

      policy = _StubPolicy()
      with (
          mock.patch.object(eval_gate, "HeadlessSDLPoPEnv", _StubEnv),
          mock.patch.object(eval_gate, "HeadlessPiBridge", _StubBridge),
          mock.patch.object(
              eval_gate.simple_agent, "run_episode", side_effect=_fake_run_episode
          ),
      ):
        return evaluate_policy_gate(
            policy,  # type: ignore[arg-type]
            [1, 2],
            episodes_per_level=2,
            max_steps=120,
            temperature=0.2,
            seed=42,
            min_level_clear_rate=min_level_clear_rate,
            baseline=baseline_arg,
        )

    # 1. Non-regressing candidate passes.
    good = _run_stub_gate({
        1: [
            {"cleared": True, "deaths": 0, "motor_steps": 35, "visited_rooms": [1, 2]},
            {"cleared": True, "deaths": 1, "motor_steps": 42, "visited_rooms": [1, 2, 3]},
        ],
        2: [
            {"cleared": True, "deaths": 0, "motor_steps": 48, "visited_rooms": [1, 2]},
            {"cleared": True, "deaths": 1, "motor_steps": 52, "visited_rooms": [1, 2]},
        ],
    })
    self.assertTrue(good.passed)
    self.assertEqual(good.overall_clear_rate, 1.0)
    self.assertAlmostEqual(good.avg_deaths, 0.5)

    # 2. Level clear_rate regression below min_level_clear_rate fails.
    lvl_regressed = _run_stub_gate({
        1: [
            {"cleared": True, "deaths": 0, "motor_steps": 40, "visited_rooms": [1]},
            {"cleared": True, "deaths": 0, "motor_steps": 40, "visited_rooms": [1]},
        ],
        2: [
            {"cleared": True, "deaths": 0, "motor_steps": 40, "visited_rooms": [1]},
            {"cleared": False, "deaths": 2, "motor_steps": 120, "visited_rooms": [1]},
        ],
    })
    self.assertFalse(lvl_regressed.passed)
    self.assertIn("L2=0.50", lvl_regressed.reason)

    # 3. Overall clear_rate regression vs baseline fails even if >= min_level_clear_rate.
    clear_regressed = _run_stub_gate(
        {
            1: [
                {"cleared": True, "deaths": 0, "motor_steps": 40, "visited_rooms": [1]},
                {"cleared": False, "deaths": 0, "motor_steps": 120, "visited_rooms": [1]},
            ],
            2: [
                {"cleared": True, "deaths": 0, "motor_steps": 40, "visited_rooms": [1]},
                {"cleared": True, "deaths": 0, "motor_steps": 40, "visited_rooms": [1]},
            ],
        },
        min_level_clear_rate=0.5,
    )
    self.assertFalse(clear_regressed.passed)
    self.assertIn("clear_rate regressed", clear_regressed.reason)

    # 4. Death spike (> baseline.avg_deaths + 0.5) fails even with 100% clears.
    death_regressed = _run_stub_gate({
        1: [
            {"cleared": True, "deaths": 2, "motor_steps": 80, "visited_rooms": [1]},
            {"cleared": True, "deaths": 1, "motor_steps": 80, "visited_rooms": [1]},
        ],
        2: [
            {"cleared": True, "deaths": 1, "motor_steps": 80, "visited_rooms": [1]},
            {"cleared": True, "deaths": 1, "motor_steps": 80, "visited_rooms": [1]},
        ],
    })
    self.assertFalse(death_regressed.passed)
    self.assertIn("avg_deaths regressed", death_regressed.reason)

  def test_evaluate_policy_gate_restores_time_sleep_on_error(self) -> None:
    orig_sleep = time.sleep
    with (
        mock.patch.object(eval_gate, "HeadlessSDLPoPEnv", _StubEnv),
        mock.patch.object(eval_gate, "HeadlessPiBridge", _StubBridge),
        mock.patch.object(
            eval_gate.simple_agent,
            "run_episode",
            side_effect=RuntimeError("boom"),
        ),
    ):
      with self.assertRaises(RuntimeError):
        evaluate_policy_gate(_StubPolicy(), [1], episodes_per_level=1)  # type: ignore[arg-type]
    self.assertIs(time.sleep, orig_sleep)

  def test_runner_rejects_regressed_candidate_and_preserves_champion(self) -> None:
    from headless import local_live_stream as lls

    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt = Path(tmpdir) / "live_ckpt.json"
      hist = Path(tmpdir) / "history.jsonl"
      broker = LocalFrameBroker(target_fps=2000.0, online_rl=True)
      runner = LocalPPOSimRunner(
          broker=broker,
          model_path="models/pop_ppo_l1234.json",
          levels=(2,),
          fps=2000.0,
          max_steps=8,
          online_rl=True,
          rl_batch_episodes=1,
          rl_checkpoint_path=ckpt,
          history_out=hist,
          rl_gate_enabled=True,
      )
      orig_w_pi2 = runner._arrays.w_pi2.copy()
      orig_policy_w_pi2 = list(runner._policy._w_pi2)

      gate_calls = 0

      def _fake_gate(
          policy: ActorCriticPolicy,
          levels: Any,
          *,
          baseline: GateResult | None = None,
          **kwargs: Any,
      ) -> GateResult:
        del policy, levels, kwargs
        nonlocal gate_calls
        gate_calls += 1
        if baseline is None:
          return GateResult(
              passed=True,
              per_level={2: {"clear_rate": 1.0, "avg_deaths": 0.0, "avg_steps": 60.0, "avg_rooms": 10.0, "clears": 2.0, "runs": 2.0}},
              overall_clear_rate=1.0,
              avg_deaths=0.0,
              avg_steps=60.0,
              elapsed_s=0.01,
              reason="baseline",
          )
        return GateResult(
            passed=False,
            per_level={2: {"clear_rate": 0.0, "avg_deaths": 2.0, "avg_steps": 200.0, "avg_rooms": 5.0, "clears": 0.0, "runs": 2.0}},
            overall_clear_rate=0.0,
            avg_deaths=2.0,
            avg_steps=200.0,
            elapsed_s=0.01,
            reason="level clear_rate below 0.66: L2=0.00",
        )

      with mock.patch.object(lls, "evaluate_policy_gate", side_effect=_fake_gate):
        runner.start()
        try:
          deadline = time.monotonic() + 10.0
          while time.monotonic() < deadline:
            health = broker.health_payload()
            if health.get("last_rl_update", {}).get("gate_status") == "REJECTED":
              break
            threading.Event().wait(0.05)
        finally:
          runner.stop()

      health = broker.health_payload()
      self.assertGreaterEqual(gate_calls, 2)
      self.assertEqual(health["generation"], 1)
      self.assertEqual(health["last_rl_update"]["gate_status"], "REJECTED")
      self.assertTrue(np.array_equal(runner._arrays.w_pi2, orig_w_pi2))
      self.assertEqual(runner._policy._w_pi2, orig_policy_w_pi2)


if __name__ == "__main__":
  absltest.main()
