"""Zero-LLM online reinforcement learning (REINFORCE + KL anchor) for local MLP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
import numpy as np

from pop_agent.local_student import LocalStudentPolicy
from pop_agent.pi_client import PiBridgeClient
from pop_agent.simple_agent import run_episode


def compute_step_reward(
    *,
    new_room: bool = False,
    button_pressed: bool = False,
    sword_picked_up: bool = False,
    potion_drunk: bool = False,
    guard_defeated: bool = False,
    cleared: bool = False,
    cycle_revisit: bool = False,
    failed_or_stalled: bool = False,
    died: bool = False,
) -> float:
  """Computes zero-cheat shaping reward strictly from live state outcomes.

  Args:
    new_room: Whether Kid discovered a previously unvisited room.
    button_pressed: Whether Kid pressed a new pressure plate / button.
    sword_picked_up: Whether Kid picked up the sword.
    potion_drunk: Whether Kid drank a red or big potion.
    guard_defeated: Whether a live guard was defeated.
    cleared: Whether Kid cleared the level.
    cycle_revisit: Whether Kid triggered a short room cycle (A->B->A / A->B->C->A).
    failed_or_stalled: Whether the skill returned a ``failed:*`` or ``timeout:*`` status.
    died: Whether Kid died during the decision step.

  Returns:
    Scalar step reward float.
  """
  reward = -0.1
  if new_room:
    reward += 1.0
  reward += 2.0 * (int(button_pressed) + int(sword_picked_up) + int(potion_drunk))
  if guard_defeated:
    reward += 3.0
  if cleared:
    reward += 20.0
  if cycle_revisit or failed_or_stalled:
    reward -= 1.5
  if died:
    reward -= 5.0
  return float(reward)


def _weights_to_arrays(weights_dict: Mapping[str, Any]) -> dict[str, np.ndarray]:
  """Extracts float64 NumPy parameter arrays from an ``mlp`` weights dictionary."""
  if str(weights_dict.get("arch", "")).lower() != "mlp":
    raise ValueError(f"Expected arch='mlp', got {weights_dict.get('arch')!r}")
  return {
      "w1": np.asarray(weights_dict["w1"], dtype=np.float64),
      "b1": np.asarray(weights_dict["b1"], dtype=np.float64),
      "w2": np.asarray(weights_dict["w2"], dtype=np.float64),
      "b2": np.asarray([float(weights_dict["b2"])], dtype=np.float64),
  }


def _arrays_to_weights(
    params: Mapping[str, np.ndarray],
    feature_dim: int,
    decimals: int = 6,
) -> dict[str, Any]:
  """Serializes NumPy MLP parameter arrays back to compact JSON dict format."""
  def _rnd(val: Any) -> Any:
    if isinstance(val, np.ndarray):
      return _rnd(val.tolist())
    if isinstance(val, list):
      return [_rnd(x) for x in val]
    num = round(float(val), decimals)
    return 0 if num == 0.0 else num

  return {
      "arch": "mlp",
      "feature_dim": int(feature_dim),
      "hidden_dim": int(params["b1"].shape[0]),
      "w1": _rnd(params["w1"]),
      "b1": _rnd(params["b1"]),
      "w2": _rnd(params["w2"]),
      "b2": _rnd(params["b2"][0]),
  }


def _mlp_forward_probs(
    params: Mapping[str, np.ndarray], x: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Runs single-step MLP forward pass for ``K`` candidate vectors."""
  z1 = x @ params["w1"].T + params["b1"]
  h1 = np.maximum(0.0, z1)
  logits = h1 @ params["w2"] + params["b2"][0]
  max_l = float(np.max(logits))
  shifted = logits - max_l
  exp_l = np.exp(shifted)
  sum_exp = float(np.sum(exp_l))
  log_pi = shifted - math.log(sum_exp)
  pi = exp_l / sum_exp
  return z1, h1, logits, pi, log_pi


def _discounted_returns(
    trajectory: Sequence[Mapping[str, Any]], gamma: float
) -> np.ndarray:
  """Computes per-step discounted returns ``G_t``, resetting across ``done``."""
  returns = np.zeros((len(trajectory),), dtype=np.float64)
  running = 0.0
  for idx in range(len(trajectory) - 1, -1, -1):
    step = trajectory[idx]
    r = float(step.get("reward", 0.0))
    if bool(step.get("done", False)):
      running = r
    else:
      running = r + gamma * running
    returns[idx] = running
  return returns


def _rl_loss_and_grads(
    params: Mapping[str, np.ndarray],
    ref_params: Mapping[str, np.ndarray],
    trajectory: Sequence[Mapping[str, Any]],
    *,
    gamma: float,
    kl_beta: float,
    entropy_coef: float,
) -> tuple[float, dict[str, np.ndarray], dict[str, float]]:
  """Computes exact REINFORCE + KL-anchor + entropy objective and gradients."""
  grads = {k: np.zeros_like(v) for k, v in params.items()}
  all_returns = _discounted_returns(trajectory, gamma)

  choice_indices: list[int] = []
  choice_x: list[np.ndarray] = []
  choice_actions: list[int] = []
  feature_dim = int(params["w1"].shape[1])

  for idx, step in enumerate(trajectory):
    cands = step.get("candidate_features") or {}
    goal = str(step.get("goal", ""))
    if len(cands) < 2 or goal not in cands:
      continue
    keys = list(cands.keys())
    x = np.zeros((len(keys), feature_dim), dtype=np.float64)
    for row_i, g_name in enumerate(keys):
      vec = np.asarray(cands[g_name], dtype=np.float64).ravel()
      use_n = min(feature_dim, vec.shape[0])
      x[row_i, :use_n] = vec[:use_n]
    choice_indices.append(idx)
    choice_x.append(x)
    choice_actions.append(keys.index(goal))

  m = len(choice_indices)
  if m == 0:
    mean_ret = float(np.mean(all_returns)) if len(all_returns) else 0.0
    return 0.0, grads, {
        "loss": 0.0,
        "pg_loss": 0.0,
        "kl_div": 0.0,
        "entropy": 0.0,
        "mean_return": mean_ret,
        "num_decisions": 0,
    }

  sel_returns = all_returns[choice_indices]
  if m == 1:
    advantages = sel_returns.copy()
  else:
    std = float(np.std(sel_returns))
    mean = float(np.mean(sel_returns))
    advantages = (sel_returns - mean) / (std + 1e-8) if std > 1e-8 else sel_returns - mean

  total_pg = 0.0
  total_kl = 0.0
  total_ent = 0.0
  inv_m = 1.0 / float(m)

  for x, act_idx, adv in zip(choice_x, choice_actions, advantages):
    z1, h1, _, pi, log_pi = _mlp_forward_probs(params, x)
    _, _, _, _, log_pi_ref = _mlp_forward_probs(ref_params, x)

    delta_kl = log_pi - log_pi_ref
    kl_t = float(np.sum(pi * delta_kl))
    ent_t = float(-np.sum(pi * log_pi))
    pg_t = float(-adv * log_pi[act_idx])

    total_pg += pg_t
    total_kl += kl_t
    total_ent += ent_t

    one_hot = np.zeros_like(pi)
    one_hot[act_idx] = 1.0
    g_logits = (
        adv * (pi - one_hot)
        + kl_beta * pi * (delta_kl - kl_t)
        + entropy_coef * pi * (log_pi + ent_t)
    ) * inv_m

    grads["b2"][0] += float(np.sum(g_logits))
    grads["w2"] += h1.T @ g_logits
    g_h1 = np.outer(g_logits, params["w2"])
    g_z1 = g_h1 * (z1 > 0.0)
    grads["w1"] += g_z1.T @ x
    grads["b1"] += np.sum(g_z1, axis=0)

  mean_pg = total_pg * inv_m
  mean_kl = total_kl * inv_m
  mean_ent = total_ent * inv_m
  total_loss = mean_pg + kl_beta * mean_kl - entropy_coef * mean_ent
  metrics = {
      "loss": float(total_loss),
      "pg_loss": float(mean_pg),
      "kl_div": float(mean_kl),
      "entropy": float(mean_ent),
      "mean_return": float(np.mean(sel_returns)),
      "num_decisions": m,
  }
  return float(total_loss), grads, metrics


def rl_update_mlp(
    weights_dict: Mapping[str, Any],
    ref_weights_dict: Mapping[str, Any],
    trajectory: Sequence[Mapping[str, Any]],
    lr: float = 1e-2,
    gamma: float = 0.95,
    kl_beta: float = 0.05,
    entropy_coef: float = 0.01,
    grad_clip: float = 1.0,
) -> tuple[dict[str, Any], dict[str, float]]:
  """Performs one REINFORCE + KL-anchor policy gradient update on ``MLP(D->32->1)``.

  Args:
    weights_dict: Current mutable MLP weights JSON dict.
    ref_weights_dict: Frozen reference MLP weights JSON dict (KL anchor).
    trajectory: Sequence of step dicts with ``candidate_features``, ``goal``, ``reward``.
    lr: Learning rate for gradient descent step.
    gamma: Return discount factor.
    kl_beta: Weight of ``KL(pi || pi_ref)`` penalty.
    entropy_coef: Weight of ``-H(pi)`` entropy bonus.
    grad_clip: Global L2 gradient norm clipping threshold (``<= 0`` disables).

  Returns:
    Tuple of ``(updated_weights_dict, metrics_dict)``.
  """
  t0 = time.perf_counter()
  params = _weights_to_arrays(weights_dict)
  ref_params = _weights_to_arrays(ref_weights_dict)
  feature_dim = int(weights_dict.get("feature_dim", params["w1"].shape[1]))

  _, grads, metrics = _rl_loss_and_grads(
      params,
      ref_params,
      trajectory,
      gamma=gamma,
      kl_beta=kl_beta,
      entropy_coef=entropy_coef,
  )
  grad_sq = sum(float(np.sum(g * g)) for g in grads.values())
  grad_norm = math.sqrt(grad_sq)
  if metrics["num_decisions"] > 0:
    scale = grad_clip / grad_norm if (grad_clip > 0.0 and grad_norm > grad_clip) else 1.0
    for key in params:
      params[key] = params[key] - lr * scale * grads[key]
  updated = _arrays_to_weights(params, feature_dim=feature_dim, decimals=6)
  metrics["grad_norm"] = float(grad_norm)
  metrics["update_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
  return updated, metrics


def save_weights_atomic(weights_dict: Mapping[str, Any], path: str | Path) -> int:
  """Atomically saves compact JSON weights to ``path`` and returns byte size."""
  dest = Path(path)
  dest.parent.mkdir(parents=True, exist_ok=True)
  tmp = dest.with_suffix(dest.suffix + ".tmp")
  tmp.write_text(json.dumps(dict(weights_dict), separators=(",", ":")), encoding="utf-8")
  os.replace(tmp, dest)
  return dest.stat().st_size


def _reset_level_for_episode(bridge: PiBridgeClient, target_level: int) -> None:
  """Resets the game cleanly to ``target_level`` start."""
  st = bridge.get_state()
  cur_lvl = int(st.get("level", 0) or 0)
  if cur_lvl == target_level:
    bridge.send_macro("restart_level")
    time.sleep(0.9)
    return
  if cur_lvl > target_level or cur_lvl < 1:
    bridge.send_events([
        {"key": "LEFTCTRL", "down": True},
        {"sleep": 0.04},
        {"key": "R", "down": True},
        {"sleep": 0.08},
        {"key": "R", "down": False},
        {"sleep": 0.04},
        {"key": "LEFTCTRL", "down": False},
    ])
    time.sleep(1.5)
    bridge.send_events([{"key": "SPACE", "down": True}, {"sleep": 0.08}, {"key": "SPACE", "down": False}])
    time.sleep(1.2)
    cur_lvl = int(bridge.get_state().get("level", 1) or 1)
  while 0 < cur_lvl < target_level:
    bridge.send_events([
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.04},
        {"key": "L", "down": True},
        {"sleep": 0.08},
        {"key": "L", "down": False},
        {"sleep": 0.04},
        {"key": "LEFTSHIFT", "down": False},
    ])
    time.sleep(1.0)
    cur_lvl = int(bridge.get_state().get("level", cur_lvl) or cur_lvl)
  if cur_lvl != target_level:
    raise RuntimeError(
        f"Pi is on level {cur_lvl}, expected level {target_level} before episode."
    )


def run_rl_training(
    *,
    bridge_url: str,
    weights_path: str | Path,
    ref_weights_path: str | Path,
    episodes: int = 5,
    max_steps: int = 160,
    temperature: float = 0.7,
    lr: float = 1e-2,
    gamma: float = 0.95,
    kl_beta: float = 0.05,
    entropy_coef: float = 0.01,
    grad_clip: float = 1.0,
    metrics_out: str | Path = "",
    use_quicksave: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
  """Runs ``episodes`` zero-LLM live episodes and updates weights after each."""
  bridge = PiBridgeClient(base_url=bridge_url, timeout_s=35.0)
  weights_dict = json.loads(Path(weights_path).read_text(encoding="utf-8"))
  ref_weights_dict = json.loads(Path(ref_weights_path).read_text(encoding="utf-8"))
  rng = random.Random(seed)
  metrics_dest = Path(metrics_out) if metrics_out else None
  if metrics_dest is not None:
    metrics_dest.parent.mkdir(parents=True, exist_ok=True)
    metrics_dest.write_text("", encoding="utf-8")

  start_st = bridge.get_state()
  target_level = int(start_st.get("level", 2) or 2)
  history: list[dict[str, Any]] = []

  for ep_idx in range(1, episodes + 1):
    _reset_level_for_episode(bridge, target_level)
    policy = LocalStudentPolicy(weights_dict)
    trajectory: list[dict[str, Any]] = []
    summary = run_episode(
        bridge=bridge,
        client=None,
        max_turns=max_steps,
        max_steps=max_steps,
        use_quicksave=use_quicksave,
        student_margin=0.0,
        student_policy=policy,
        student_temperature=temperature,
        student_rng=rng,
        rl_trajectory_out=trajectory,
        reward_fn=compute_step_reward,
    )
    total_reward = round(sum(float(s["reward"]) for s in trajectory), 3)
    weights_dict, upd = rl_update_mlp(
        weights_dict,
        ref_weights_dict,
        trajectory,
        lr=lr,
        gamma=gamma,
        kl_beta=kl_beta,
        entropy_coef=entropy_coef,
        grad_clip=grad_clip,
    )
    save_weights_atomic(weights_dict, weights_path)
    row = {
        "episode": ep_idx,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "start_level": summary["start_level"],
        "cleared": bool(summary["cleared"]),
        "total_reward": total_reward,
        "mean_return": round(float(upd["mean_return"]), 4),
        "num_rooms": len(summary["visited_rooms"]),
        "visited_rooms": summary["visited_rooms"],
        "guards_defeated": int(summary["guards_defeated"]),
        "deaths": int(summary["deaths"]),
        "motor_steps": int(summary["motor_steps"]),
        "s0_calls": int(summary["s0_calls"]),
        "api_calls": int(summary["api_calls"]),
        "kl_div": round(float(upd["kl_div"]), 5),
        "entropy": round(float(upd["entropy"]), 5),
        "grad_norm": round(float(upd["grad_norm"]), 5),
        "update_ms": float(upd["update_ms"]),
        "wall_sec": float(summary["wall_sec"]),
        "num_decisions": int(upd["num_decisions"]),
    }
    history.append(row)
    if metrics_dest is not None:
      with metrics_dest.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    logging.info(
        "Ep %d/%d | cleared=%s | reward=%.2f | rooms=%d | guards=%d | deaths=%d | steps=%d | kl=%.4f | ent=%.4f | upd=%.2fms",
        ep_idx,
        episodes,
        row["cleared"],
        row["total_reward"],
        row["num_rooms"],
        row["guards_defeated"],
        row["deaths"],
        row["motor_steps"],
        row["kl_div"],
        row["entropy"],
        row["update_ms"],
    )
  return history


def main(argv: Sequence[str]) -> None:
  """Abseil CLI entrypoint for zero-LLM online RL self-improvement."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected arguments: {argv[1:]}")
  f = flags.FLAGS
  history = run_rl_training(
      bridge_url=f.bridge_url,
      weights_path=f.weights_path,
      ref_weights_path=f.ref_weights_path,
      episodes=f.episodes,
      max_steps=f.max_steps,
      temperature=f.temperature,
      lr=f.lr,
      gamma=f.gamma,
      kl_beta=f.kl_beta,
      entropy_coef=f.entropy_coef,
      grad_clip=f.grad_clip,
      metrics_out=f.metrics_out,
      use_quicksave=f.use_quicksave,
      seed=f.seed,
  )
  print(json.dumps(history, indent=2))


if __name__ == "__main__":
  flags.DEFINE_string("bridge_url", "http://192.168.86.57:8765", "Pi bridge URL.")
  flags.DEFINE_string(
      "weights_path",
      "models/student_mlp_rl.json",
      "Mutable compact JSON MLP weights path.",
  )
  flags.DEFINE_string(
      "ref_weights_path",
      "models/student_mlp_rl_base.json",
      "Frozen reference MLP weights path for KL anchor.",
  )
  flags.DEFINE_integer("episodes", 5, "Number of online RL episodes.", lower_bound=1)
  flags.DEFINE_integer("max_steps", 160, "Max motor steps per episode.", lower_bound=1)
  flags.DEFINE_float("temperature", 0.7, "Exploration softmax temperature.")
  flags.DEFINE_float("lr", 1e-2, "REINFORCE learning rate.")
  flags.DEFINE_float("gamma", 0.95, "Return discount factor.")
  flags.DEFINE_float("kl_beta", 0.05, "KL divergence penalty coefficient.")
  flags.DEFINE_float("entropy_coef", 0.01, "Entropy bonus coefficient.")
  flags.DEFINE_float("grad_clip", 1.0, "Global gradient L2 clip norm.")
  flags.DEFINE_string(
      "metrics_out",
      "data/rl_learning_curve.jsonl",
      "JSONL path to append per-episode RL metrics.",
  )
  flags.DEFINE_boolean(
      "use_quicksave", False, "Keep False so QUICKSAVE.SAV is untouched."
  )
  flags.DEFINE_integer("seed", 42, "Random seed for temperature sampling.")
  app.run(main)
