"""Unit tests for headless ActorCriticPolicy, BPTT PPO gradients, and zero-LLM guards."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import random
import tempfile

from absl.testing import absltest
import numpy as np

from headless.ppo_policy import (
    ActorCriticPolicy,
    NumpyPolicyArrays,
    episode_ppo_loss_and_grads,
    forward_step_numpy,
)


class PpoHeadlessTest(absltest.TestCase):
  """Tests recurrent ActorCriticPolicy inference, parity, and BPTT grads."""

  def test_init_forward_and_recurrent_memory_update(self) -> None:
    policy = ActorCriticPolicy.init_random(seed=42)
    # 30*128+128 + 128*64+64 + 32*96+32 + 32*96+32 + 32*96+32 + 32 + 96 + 1
    self.assertEqual(policy.num_params, 21665)

    rng = random.Random(7)
    feats = {
        "GO_LEFT": [rng.gauss(0.0, 1.0) for _ in range(30)],
        "GO_RIGHT": [rng.gauss(0.0, 1.0) for _ in range(30)],
        "PRESS_BUTTON": [rng.gauss(0.0, 1.0) for _ in range(30)],
    }

    policy.reset_memory()
    logits_0, v_0, h_1 = policy.forward_step_python(feats, update_memory=True)
    self.assertEqual(set(logits_0.keys()), set(feats.keys()))
    self.assertTrue(math.isfinite(v_0))
    self.assertEqual(len(h_1), 32)
    self.assertGreater(sum(abs(x) for x in h_1), 0.0)

    # Feeding identical features with updated h_1 must shift logits & value.
    logits_1, v_1, h_2 = policy.forward_step_python(feats, update_memory=True)
    self.assertNotEqual(v_0, v_1)
    max_diff = max(abs(logits_1[g] - logits_0[g]) for g in feats)
    self.assertGreater(max_diff, 1e-6)
    self.assertGreater(sum(abs(a - b) for a, b in zip(h_1, h_2)), 1e-6)

    # Resetting memory restores identical step-0 outputs.
    policy.reset_memory()
    logits_reset, v_reset, _ = policy.forward_step_python(
        feats, update_memory=False
    )
    self.assertAlmostEqual(v_0, v_reset, places=12)
    for g in feats:
      self.assertAlmostEqual(logits_0[g], logits_reset[g], places=12)

  def test_json_roundtrip_and_numpy_python_parity(self) -> None:
    policy = ActorCriticPolicy.init_random(seed=123)
    rng = np.random.default_rng(99)

    with tempfile.TemporaryDirectory() as td:
      path = Path(td) / "ppo_test.json"
      policy.save(path, decimals=6)
      loaded = ActorCriticPolicy.from_file(path)

    loaded.reset_memory()
    arrays = NumpyPolicyArrays.from_policy(loaded)
    h_np = np.zeros((loaded.mem_dim,), dtype=np.float64)

    for step in range(4):
      k = 2 + step
      x = rng.normal(0.0, 0.8, size=(k, loaded.feature_dim))
      feats = {f"G_{i}": x[i].tolist() for i in range(k)}
      logits_py, val_py, h_py = loaded.forward_step_python(
          feats, update_memory=True
      )
      pi_np, _, val_np, cache = forward_step_numpy(arrays, x, h_np)
      h_np = cache["h_t"]

      self.assertLess(abs(val_py - val_np), 1e-4)
      self.assertLess(float(np.max(np.abs(np.asarray(h_py) - h_np))), 1e-4)

      max_l = max(logits_py.values())
      exps = [math.exp(logits_py[f"G_{i}"] - max_l) for i in range(k)]
      z = sum(exps)
      pi_py = np.asarray([e / z for e in exps], dtype=np.float64)
      self.assertLess(float(np.max(np.abs(pi_py - pi_np))), 1e-4)

  def test_decide_interface(self) -> None:
    policy = ActorCriticPolicy.init_random(seed=5)
    state = {
        "level": 1,
        "drawn_room": 1,
        "have_sword": 0,
        "hitp_curr": 3,
        "hitp_max": 3,
        "room_links": {"left": 0, "right": 2, "up": 0, "down": 0},
        "grid": ["##########", "#........#", "#..K..B..#", "##########"],
        "gates": [],
        "kid": {"room": 1, "col": 3, "row": 2, "alive": True, "sword": 0},
        "guard": {"room": 0, "alive": False},
    }
    goals = {"GO_RIGHT": "Go right", "PRESS_BUTTON": "Press button"}
    dec = policy.decide(state, fog=None, goals=goals, temperature=0.0)
    self.assertIn(dec.goal, goals)
    self.assertAlmostEqual(sum(dec.probs.values()), 1.0, places=6)
    self.assertGreaterEqual(dec.confidence, 0.0)
    self.assertGreaterEqual(dec.margin, 0.0)

  def test_ppo_bptt_finite_difference_gradients(self) -> None:
    policy = ActorCriticPolicy.init_random(
        seed=17, feature_dim=6, enc1_dim=8, enc2_dim=5, mem_dim=4, pi_hid_dim=4
    )
    arrays = NumpyPolicyArrays.from_policy(policy)
    rng = np.random.default_rng(2026)

    # Craft 4 steps with both positive/negative advantages so PPO clip triggers
    # on some steps and stays unclipped on others.
    steps = []
    h_curr = np.zeros((4,), dtype=np.float64)
    for t in range(4):
      k = 3 + (t % 2)
      x = rng.normal(0.0, 0.9, size=(k, 6))
      _, log_pi, _, cache = forward_step_numpy(arrays, x, h_curr)
      h_curr = cache["h_t"]
      act = t % k
      # Offset old_logp slightly on t=1,2 to exercise active + clipped branches.
      old_logp = float(log_pi[act]) - (0.35 if t == 1 else -0.35 if t == 2 else 0.0)
      adv = 1.2 if t % 2 == 0 else -0.9
      ret = 0.7 * (t - 1.5)
      steps.append({
          "x": x,
          "action_idx": act,
          "old_logp": old_logp,
          "advantage": adv,
          "return": ret,
      })

    _, analytic = episode_ppo_loss_and_grads(
        arrays,
        steps,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.02,
        loss_scale=0.25,
    )

    eps = 1e-6
    for name, arr in arrays.as_dict().items():
      grad = analytic[name]
      self.assertEqual(grad.shape, arr.shape, msg=f"Shape mismatch for {name}")
      flat_arr = arr.reshape(-1)
      flat_grad = grad.reshape(-1)
      # Check every element of small tensors, up to 24 random elements for larger mats.
      indices = (
          range(flat_arr.size)
          if flat_arr.size <= 32
          else rng.choice(flat_arr.size, size=24, replace=False)
      )
      for idx in indices:
        orig = float(flat_arr[idx])
        flat_arr[idx] = orig + eps
        m_plus, _ = episode_ppo_loss_and_grads(
            arrays, steps, clip_eps=0.2, vf_coef=0.5, ent_coef=0.02, loss_scale=0.25
        )
        flat_arr[idx] = orig - eps
        m_minus, _ = episode_ppo_loss_and_grads(
            arrays, steps, clip_eps=0.2, vf_coef=0.5, ent_coef=0.02, loss_scale=0.25
        )
        flat_arr[idx] = orig
        fd = (m_plus["total_loss"] - m_minus["total_loss"]) / (2.0 * eps)
        err = abs(float(flat_grad[idx]) - fd)
        self.assertLess(
            err,
            1e-5,
            msg=(
                f"Grad mismatch {name}[{idx}]: analytic={flat_grad[idx]:.8f}, "
                f"fd={fd:.8f}"
            ),
        )

  def test_ppo_bptt_ref_kl_finite_difference_gradients(self) -> None:
    rng = np.random.default_rng(19)
    policy = ActorCriticPolicy.init_random(
        seed=19, feature_dim=6, enc1_dim=8, enc2_dim=6, mem_dim=4, pi_hid_dim=5
    )
    ref_policy = ActorCriticPolicy.init_random(
        seed=23, feature_dim=6, enc1_dim=8, enc2_dim=6, mem_dim=4, pi_hid_dim=5
    )
    arrays = NumpyPolicyArrays.from_policy(policy)
    ref_arrays = NumpyPolicyArrays.from_policy(ref_policy)
    steps = []
    h_curr = np.zeros((4,), dtype=np.float64)
    for t in range(3):
      k = 3 + (t % 2)
      x = rng.normal(0.0, 0.8, size=(k, 6))
      _, log_pi, _, cache = forward_step_numpy(arrays, x, h_curr)
      h_curr = cache["h_t"]
      act = t % k
      steps.append({
          "x": x,
          "action_idx": act,
          "old_logp": float(log_pi[act]),
          "advantage": 0.7 if t == 0 else -0.5,
          "return": 0.4 * t,
      })

    m0, analytic = episode_ppo_loss_and_grads(
        arrays,
        steps,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        ref_arrays=ref_arrays,
        kl_beta=0.2,
        loss_scale=1.0 / 3.0,
    )
    self.assertGreater(m0["ref_kl"], 0.0)
    eps = 1e-6
    for name, arr in arrays.as_dict().items():
      flat_arr = arr.reshape(-1)
      flat_grad = analytic[name].reshape(-1)
      indices = (
          range(flat_arr.size)
          if flat_arr.size <= 16
          else rng.choice(flat_arr.size, size=12, replace=False)
      )
      for idx in indices:
        orig = float(flat_arr[idx])
        flat_arr[idx] = orig + eps
        m_plus, _ = episode_ppo_loss_and_grads(
            arrays,
            steps,
            clip_eps=0.2,
            vf_coef=0.5,
            ent_coef=0.01,
            ref_arrays=ref_arrays,
            kl_beta=0.2,
            loss_scale=1.0 / 3.0,
        )
        flat_arr[idx] = orig - eps
        m_minus, _ = episode_ppo_loss_and_grads(
            arrays,
            steps,
            clip_eps=0.2,
            vf_coef=0.5,
            ent_coef=0.01,
            ref_arrays=ref_arrays,
            kl_beta=0.2,
            loss_scale=1.0 / 3.0,
        )
        flat_arr[idx] = orig
        fd = (m_plus["total_loss"] - m_minus["total_loss"]) / (2.0 * eps)
        self.assertLess(abs(float(flat_grad[idx]) - fd), 1e-5)

  def test_zero_genai_imports(self) -> None:
    root = Path(__file__).resolve().parents[1] / "headless"
    for py_name in ("ppo_policy.py", "train_ppo_headless.py", "headless_bridge.py"):
      py_path = root / py_name
      if not py_path.exists():
        continue
      tree = ast.parse(py_path.read_text(encoding="utf-8"))
      for node in ast.walk(tree):
        if isinstance(node, ast.Import):
          for alias in node.names:
            self.assertNotIn("genai", alias.name)
        elif isinstance(node, ast.ImportFrom):
          mod = node.module or ""
          self.assertNotIn("genai", mod)


if __name__ == "__main__":
  absltest.main()
