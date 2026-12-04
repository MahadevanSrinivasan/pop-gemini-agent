"""Unit tests for zero-LLM online RL self-improvement engine."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import random
from unittest import mock

from absl.testing import absltest
import numpy as np

from pop_agent.local_student import LocalStudentPolicy
from pop_agent.rl_self_improve import _rl_loss_and_grads
from pop_agent.rl_self_improve import _weights_to_arrays
from pop_agent.rl_self_improve import compute_step_reward
from pop_agent.rl_self_improve import rl_update_mlp
from pop_agent.simple_agent import run_episode


def _toy_mlp(feature_dim: int = 4, hidden_dim: int = 8, seed: int = 7) -> dict:
  """Builds a small deterministic MLP weights dict for testing."""
  rng = np.random.default_rng(seed)
  return {
      "arch": "mlp",
      "feature_dim": feature_dim,
      "hidden_dim": hidden_dim,
      "w1": rng.normal(0.0, 0.3, size=(hidden_dim, feature_dim)).tolist(),
      "b1": rng.normal(0.0, 0.05, size=(hidden_dim,)).tolist(),
      "w2": rng.normal(0.0, 0.3, size=(hidden_dim,)).tolist(),
      "b2": 0.0,
  }


class RlSelfImproveTest(absltest.TestCase):
  """Tests reward shaping, finite-diff gradients, convergence, and zero-LLM safety."""

  def test_compute_step_reward_values(self) -> None:
    self.assertAlmostEqual(compute_step_reward(), -0.1)
    self.assertAlmostEqual(compute_step_reward(new_room=True), 0.9)
    self.assertAlmostEqual(
        compute_step_reward(button_pressed=True, sword_picked_up=True, potion_drunk=True),
        5.9,
    )
    self.assertAlmostEqual(compute_step_reward(guard_defeated=True), 2.9)
    self.assertAlmostEqual(compute_step_reward(cleared=True), 19.9)
    self.assertAlmostEqual(compute_step_reward(cycle_revisit=True), -1.6)
    self.assertAlmostEqual(compute_step_reward(failed_or_stalled=True), -1.6)
    self.assertAlmostEqual(compute_step_reward(died=True), -5.1)

  def test_local_student_temperature_sampling(self) -> None:
    weights = {
        "arch": "linear",
        "feature_dim": 2,
        "w": [1.0, 0.0],
        "b": 0.0,
    }
    policy = LocalStudentPolicy(weights)
    cands = {"GO_LEFT": [0.2, 0.0], "GO_RIGHT": [0.0, 0.0]}

    # Deterministic greedy at temperature=0.0 always picks GO_LEFT.
    greedy = {
        policy.decide_from_extracted(None, cands, temperature=0.0).goal
        for _ in range(10)
    }
    self.assertEqual(greedy, {"GO_LEFT"})

    # Stochastic sampling at temperature=1.0 explores both choices deterministically with rng.
    rng = random.Random(123)
    samples = [
        policy.decide_from_extracted(None, cands, temperature=1.0, rng=rng).goal
        for _ in range(40)
    ]
    self.assertIn("GO_LEFT", samples)
    self.assertIn("GO_RIGHT", samples)

  def test_finite_difference_gradients(self) -> None:
    weights = _toy_mlp(feature_dim=4, hidden_dim=6, seed=11)
    ref_weights = _toy_mlp(feature_dim=4, hidden_dim=6, seed=29)
    params = _weights_to_arrays(weights)
    ref_params = _weights_to_arrays(ref_weights)

    trajectory = [
        {
            "candidate_features": {
                "GO_LEFT": [1.0, 0.2, -0.5, 0.3],
                "GO_RIGHT": [-0.3, 0.8, 0.4, -0.2],
                "GO_UP": [0.1, -0.4, 0.9, 0.5],
            },
            "goal": "GO_LEFT",
            "reward": 1.2,
            "done": False,
        },
        {
            "candidate_features": {},  # Forced turn still propagates reward.
            "goal": "FIGHT_GUARD",
            "reward": 3.0,
            "done": True,
        },
        {
            "candidate_features": {
                "GO_LEFT": [0.4, -0.6, 0.2, 0.9],
                "PRESS_BUTTON": [0.9, 0.5, -0.1, 0.2],
            },
            "goal": "PRESS_BUTTON",
            "reward": -1.6,
            "done": False,
        },
    ]

    _, grads, metrics = _rl_loss_and_grads(
        params,
        ref_params,
        trajectory,
        gamma=0.95,
        kl_beta=0.05,
        entropy_coef=0.01,
    )
    self.assertEqual(metrics["num_decisions"], 2)

    eps = 1e-6
    max_err = 0.0
    for name, arr in params.items():
      it = np.nditer(arr, flags=["multi_index"])
      while not it.finished:
        idx = it.multi_index
        orig = float(arr[idx])
        arr[idx] = orig + eps
        l_plus, _, _ = _rl_loss_and_grads(
            params, ref_params, trajectory, gamma=0.95, kl_beta=0.05, entropy_coef=0.01
        )
        arr[idx] = orig - eps
        l_minus, _, _ = _rl_loss_and_grads(
            params, ref_params, trajectory, gamma=0.95, kl_beta=0.05, entropy_coef=0.01
        )
        arr[idx] = orig
        num_grad = (l_plus - l_minus) / (2.0 * eps)
        ana_grad = float(grads[name][idx])
        denom = max(1.0, abs(num_grad), abs(ana_grad))
        max_err = max(max_err, abs(num_grad - ana_grad) / denom)
        it.iternext()

    self.assertLess(max_err, 1e-6)

  def test_toy_two_goal_convergence_with_kl_anchor(self) -> None:
    ref_weights = {
        "arch": "mlp",
        "feature_dim": 4,
        "hidden_dim": 8,
        "w1": np.eye(8, 4, dtype=np.float64).tolist(),
        "b1": [0.0] * 8,
        "w2": [0.0] * 8,
        "b2": 0.0,
    }
    weights = dict(ref_weights)
    cands = {
        "GOOD": [1.0, 0.0, 0.0, 0.0],
        "BAD": [0.0, 1.0, 0.0, 0.0],
    }

    init_prob = LocalStudentPolicy(weights).decide_from_extracted(None, cands).probs["GOOD"]
    self.assertAlmostEqual(init_prob, 0.5, places=4)

    rng = random.Random(42)
    last_metrics: dict[str, float] = {}
    for _ in range(80):
      policy = LocalStudentPolicy(weights)
      traj = []
      for _ in range(8):
        dec = policy.decide_from_extracted(None, cands, temperature=0.7, rng=rng)
        rew = 3.0 if dec.goal == "GOOD" else -2.0
        traj.append({
            "candidate_features": cands,
            "goal": dec.goal,
            "reward": rew,
            "done": True,
        })
      weights, last_metrics = rl_update_mlp(
          weights,
          ref_weights,
          traj,
          lr=0.1,
          gamma=0.95,
          kl_beta=0.05,
          entropy_coef=0.01,
          grad_clip=1.0,
      )

    final_prob = LocalStudentPolicy(weights).decide_from_extracted(None, cands).probs["GOOD"]
    self.assertGreater(final_prob, 0.95)
    self.assertGreater(last_metrics["kl_div"], 0.0)
    self.assertGreaterEqual(last_metrics["update_ms"], 0.0)

  def test_zero_llm_imports_and_rollout_hook(self) -> None:
    src_path = (
        Path(__file__).resolve().parents[1] / "src" / "pop_agent" / "rl_self_improve.py"
    )
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
      if isinstance(node, ast.Import):
        for alias in node.names:
          self.assertNotIn("genai", alias.name)
      elif isinstance(node, ast.ImportFrom):
        self.assertNotIn("genai", node.module or "")
        self.assertNotIn("google", node.module or "")
    for call_node in ast.walk(tree):
      if isinstance(call_node, ast.Name):
        self.assertNotEqual(call_node.id, "genai")

    # Smoke-test run_episode zero-LLM RL trajectory capture without GEMINI_API_KEY.
    s0 = {
        "ok": True,
        "level": 2,
        "drawn_room": 5,
        "have_sword": 1,
        "hitp_curr": 3,
        "hitp_max": 3,
        "guardhp_curr": 0,
        "kid": {"room": 5, "col": 3, "row": 1, "x": 110, "y": 118, "dir": "L", "action": 0, "alive": True, "sword": 0},
        "guard": {"room": 0, "col": 0, "row": 0, "alive": False, "hp": 0},
        "room_links": {"left": 4, "right": 6, "up": 0, "down": 0},
        "above_bottom_row": "",
        "below_top_row": "",
        "left_edge_col": "...",
        "right_edge_col": "...",
        "grid": ["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        "gates": [],
    }
    s_clr = dict(s0, level=3)
    br = mock.MagicMock()
    br.get_state.side_effect = [s0, s_clr]
    br.send_skill.return_value = {"status": "reached", "reason": "room_changed", "room_changed": True}
    weights = _toy_mlp(feature_dim=30, hidden_dim=32, seed=3)
    traj: list[dict] = []
    with mock.patch("pop_agent.simple_agent.time.sleep"), mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
      summary = run_episode(
          br,
          client=None,
          max_steps=5,
          student_margin=0.0,
          student_policy=LocalStudentPolicy(weights),
          student_temperature=0.7,
          student_rng=random.Random(1),
          rl_trajectory_out=traj,
          reward_fn=compute_step_reward,
      )
    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["api_calls"], 0)
    self.assertEqual(len(traj), 1)
    self.assertEqual(len(traj[0]["candidate_features"]), 2)
    self.assertGreater(traj[0]["reward"], 15.0)


if __name__ == "__main__":
  absltest.main()
