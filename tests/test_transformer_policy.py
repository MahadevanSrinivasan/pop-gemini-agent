"""Unit tests for pure-NumPy CausalTransformerPolicy and Colab training notebook."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import tempfile
import time

from absl.testing import absltest
import numpy as np

from headless.ppo_policy import ActorCriticPolicy, load_policy
from headless.transformer_policy import CausalTransformerPolicy
from pop_agent.local_student import StudentDecision


def _sample_state(room: int = 1, col: int = 3) -> dict[str, object]:
  """Builds a minimal valid SDLPoP room state for ``decide()`` tests."""
  return {
      "level": 1,
      "drawn_room": room,
      "have_sword": 0,
      "hitp_curr": 3,
      "hitp_max": 3,
      "room_links": {"left": 0, "right": 2, "up": 0, "down": 0},
      "grid": ["##########", "#........#", "#..K..B..#", "##########"],
      "gates": [],
      "kid": {"room": room, "col": col, "row": 2, "alive": True, "sword": 0},
      "guard": {"room": 0, "alive": False},
  }


class TransformerPolicyTest(absltest.TestCase):
  """Verifies CausalTransformerPolicy architecture, parity, speed, and notebook."""

  def test_param_count_within_budget(self) -> None:
    policy = CausalTransformerPolicy.init_random(seed=42)
    self.assertGreaterEqual(policy.param_count, 80_000)
    self.assertLessEqual(policy.param_count, 160_000)
    self.assertEqual(policy.param_count, policy.num_params)
    self.assertEqual(policy.param_count, 94_210)

  def test_forward_and_decide_valid_distribution(self) -> None:
    policy = CausalTransformerPolicy.init_random(seed=7)
    goals = {
        "GO_LEFT": "Go left",
        "GO_RIGHT": "Go right",
        "PRESS_BUTTON": "Press button",
    }
    dec = policy.decide(_sample_state(), fog=None, goals=goals, temperature=0.0)
    self.assertIsInstance(dec, StudentDecision)
    self.assertIn(dec.goal, goals)
    self.assertEqual(set(dec.probs.keys()), set(goals.keys()))
    self.assertAlmostEqual(sum(dec.probs.values()), 1.0, places=6)
    self.assertTrue(all(0.0 <= p <= 1.0 for p in dec.probs.values()))
    self.assertGreaterEqual(dec.confidence, 0.0)
    self.assertGreaterEqual(dec.margin, 0.0)
    self.assertGreaterEqual(dec.latency_ms, 0.0)
    self.assertTrue(math.isfinite(policy.last_value))

  def test_reset_memory_determinism_and_sliding_window_70_steps(self) -> None:
    policy = CausalTransformerPolicy.init_random(seed=11)
    rng = np.random.default_rng(2026)
    goals = ("GO_LEFT", "GO_RIGHT", "GO_UP", "PRESS_BUTTON")

    step0_feats = {g: rng.normal(0.0, 1.0, size=30).tolist() for g in goals}
    policy.reset_memory()
    logits_0, val_0 = policy.forward_step(step0_feats, update_memory=True)
    self.assertEqual(len(policy._history), 1)

    # Identical features on step 1 must produce shifted logits & value due to causal history.
    logits_1, val_1 = policy.forward_step(step0_feats, update_memory=True)
    self.assertNotEqual(val_0, val_1)
    self.assertGreater(max(abs(logits_1[g] - logits_0[g]) for g in goals), 1e-6)

    # Run 70 consecutive decisions (> max_context=64) without overflow or NaNs.
    for t in range(70):
      st = _sample_state(room=1 + (t % 3), col=1 + (t % 7))
      dec = policy.decide(
          st,
          fog=None,
          goals={"GO_LEFT": "Left", "GO_RIGHT": "Right", "PRESS_BUTTON": "Btn"},
          temperature=0.2,
      )
      self.assertAlmostEqual(sum(dec.probs.values()), 1.0, places=6)
      self.assertTrue(math.isfinite(policy.last_value))
    self.assertEqual(len(policy._history), 64)

    # reset_memory() must clear history and restore exact step-0 determinism.
    policy.reset_memory()
    self.assertEqual(len(policy._history), 0)
    logits_reset, val_reset = policy.forward_step(step0_feats, update_memory=False)
    self.assertAlmostEqual(val_0, val_reset, places=12)
    for g in goals:
      self.assertAlmostEqual(logits_0[g], logits_reset[g], places=12)

  def test_json_roundtrip_load_policy_bit_exact(self) -> None:
    policy = CausalTransformerPolicy.init_random(seed=99)
    rng = np.random.default_rng(1234)
    trajs = [
        {f"G_{i}": rng.normal(0.0, 0.8, size=30).tolist() for i in range(2 + (t % 4))}
        for t in range(8)
    ]

    with tempfile.TemporaryDirectory() as td:
      path = Path(td) / "transformer_test.json"
      policy.save(path)
      loaded_factory = load_policy(path)
      loaded_delegated = ActorCriticPolicy.from_file(path)

    self.assertIsInstance(loaded_factory, CausalTransformerPolicy)
    self.assertIsInstance(loaded_delegated, CausalTransformerPolicy)

    policy.reset_memory()
    loaded_factory.reset_memory()
    loaded_delegated.reset_memory()

    max_err = 0.0
    for feats in trajs:
      l_orig, v_orig = policy.forward_step(feats, update_memory=True)
      l_fac, v_fac = loaded_factory.forward_step(feats, update_memory=True)
      l_del, v_del = loaded_delegated.forward_step(feats, update_memory=True)
      self.assertLess(abs(v_orig - v_fac), 1e-6)
      self.assertLess(abs(v_orig - v_del), 1e-6)
      for g in feats:
        max_err = max(max_err, abs(l_orig[g] - l_fac[g]), abs(l_orig[g] - l_del[g]))
    self.assertLess(max_err, 1e-6)

  def test_cpu_inference_p50_under_15ms(self) -> None:
    policy = CausalTransformerPolicy.init_random(seed=5)
    state = _sample_state()
    goals = {
        "GO_LEFT": "Go left",
        "GO_RIGHT": "Go right",
        "GO_UP": "Go up",
        "PRESS_BUTTON": "Press button",
    }
    policy.reset_memory()
    # Warm up once then measure 70 steps covering full 64-token context.
    policy.decide(state, fog=None, goals=goals, temperature=0.0)
    latencies_ms: list[float] = []
    for _ in range(70):
      t0 = time.perf_counter()
      policy.decide(state, fog=None, goals=goals, temperature=0.0)
      latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    latencies_ms.sort()
    p50_ms = latencies_ms[len(latencies_ms) // 2]
    self.assertLess(p50_ms, 15.0, msg=f"CPU p50 latency too high: {p50_ms:.3f} ms")

  def test_colab_notebook_valid_ipynb_and_python_syntax(self) -> None:
    root = Path(__file__).resolve().parents[1]
    nb_path = root / "notebooks" / "train_transformer_colab.ipynb"
    self.assertTrue(nb_path.is_file(), msg=f"Missing notebook: {nb_path}")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    self.assertEqual(nb.get("nbformat"), 4)
    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
    self.assertGreaterEqual(len(code_cells), 4)
    self.assertGreaterEqual(len(md_cells), 4)
    for idx, cell in enumerate(code_cells):
      src = "".join(cell.get("source", ()))
      self.assertTrue(src.strip(), msg=f"Empty code cell {idx}")
      ast.parse(src)

  def test_zero_genai_imports_and_loc_budget(self) -> None:
    py_path = Path(__file__).resolve().parents[1] / "headless" / "transformer_policy.py"
    src = py_path.read_text(encoding="utf-8")
    self.assertLess(len(src.splitlines()), 300)
    tree = ast.parse(src)
    for node in ast.walk(tree):
      if isinstance(node, ast.Import):
        for alias in node.names:
          self.assertNotIn("genai", alias.name)
      elif isinstance(node, ast.ImportFrom):
        self.assertNotIn("genai", node.module or "")


if __name__ == "__main__":
  absltest.main()
