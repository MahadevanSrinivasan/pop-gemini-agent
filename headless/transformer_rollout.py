"""PyTorch rollout recorder and multi-teacher BC collector for CausalTransformerNet."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import random
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from headless.eval_gate import GateResult
from headless.headless_bridge import HeadlessPiBridge
from headless.ppo_policy import load_policy
from headless.ppo_rollout import ArchiveCell, RolloutRecorder, ppo_reward
from pop_agent import simple_agent
from pop_agent.distill_features import extract_candidate_features
from pop_agent.local_student import StudentDecision


class TorchRolloutRecorder(RolloutRecorder):
  """Collects PPO rollout tensors and Go-Explore archive cells for PyTorch."""

  def __init__(
      self,
      net: Any,
      rng: random.Random,
      archive: dict[int, dict[tuple[int, int, int, int, int], ArchiveCell]],
      bridge: HeadlessPiBridge,
      current_level: int,
  ) -> None:
    """Initializes recorder wrapping a ``CausalTransformerNet``."""
    super().__init__(
        arrays=None, feature_dim=net.feature_dim, mem_dim=net.d_model, rng=rng,  # type: ignore[arg-type]
        archive=archive, bridge=bridge, current_level=current_level, capture_archive=True,
    )
    self.net = net
    self.hist_tokens: list[torch.Tensor] = []
    self.init_hist_tokens: list[torch.Tensor] = []
    self._preserve_next_reset = False

  def _hist_array(self) -> np.ndarray:
    return np.stack([t.numpy() for t in self.hist_tokens], axis=0) if self.hist_tokens else np.zeros((0, self.net.d_model), dtype=np.float32)

  def reset_memory(self, h_init: Sequence[Any] | None = None) -> None:
    """Resets or restores sliding-window context tokens."""
    if h_init is None and self._preserve_next_reset:
      self._preserve_next_reset = False
      return
    self.hist_tokens = [torch.tensor(v, dtype=torch.float32) for v in (h_init or ())[-self.net.max_context :]]
    self.init_hist_tokens = [t.clone() for t in self.hist_tokens]
    self._h = self._hist_array()
    self._preserve_next_reset = bool(self.hist_tokens)

  def mark_restart(self) -> None:
    """Marks that a level restart occurred before the next decision."""
    self._preserve_next_reset = False
    super().mark_restart()

  def decide(
      self, state: Mapping[str, Any], fog: Any, goals: Mapping[str, str], *,
      entered_from: int | None = None, room_turns: int = 0, blocked_goals: Sequence[str] = (),
      recent_rooms: Sequence[int] = (), temperature: float = 0.0, rng: random.Random | None = None,
  ) -> StudentDecision:
    """Runs single-step PyTorch inference and logs decision tensors."""
    t0 = time.perf_counter()
    feats = extract_candidate_features(
        state=state, fog=fog, goals=goals, entered_from=entered_from,
        room_turns=room_turns, blocked_goals=blocked_goals, recent_rooms=recent_rooms,
    )
    keys = list(feats.keys())
    x_np = np.asarray([feats[g] for g in keys], dtype=np.float32)
    self._last_fog = fog
    self._h = self._hist_array()
    self._maybe_archive_cell(state, fog, self._h)
    logits_t, val_t, tok = self.net.forward_step_single(torch.from_numpy(x_np), self.hist_tokens)
    self.hist_tokens = (self.hist_tokens + [tok])[-self.net.max_context :]
    log_pi = F.log_softmax(logits_t, dim=0).numpy()
    pi = np.exp(log_pi)
    logits_np = logits_t.numpy()
    ranked = sorted((float(p) for p in pi), reverse=True)
    sampler = rng if rng is not None else self.rng
    if temperature > 0.0 and len(keys) > 1:
      weights = np.exp((logits_np - np.max(logits_np)) / float(temperature))
      act_idx = int(sampler.choices(range(len(keys)), weights=weights.tolist(), k=1)[0])
    else:
      act_idx = int(np.argmax(pi))

    self.records.append(SimpleNamespace(  # type: ignore[arg-type]
        x=x_np, action_idx=act_idx, old_logp=float(log_pi[act_idx]), value=float(val_t.item()),
        reward=0.0, n_sub=1, done=False, restarted_before=self._pending_restart, h_prev=None,
    ))
    self._pending_restart = False
    return StudentDecision(
        goal=keys[act_idx], confidence=float(pi[act_idx]),
        margin=float(ranked[0] - (ranked[1] if len(ranked) > 1 else 0.0)),
        probs={g: float(pi[i]) for i, g in enumerate(keys)},
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


def collect_bc_episodes(
    bridge: HeadlessPiBridge,
    teacher_paths: Sequence[Any],
    levels: Sequence[int],
    *,
    per_level: int = 4,
    max_steps: int = 220,
    gamma: float = 0.98,
    seed: int = 42,
) -> list[tuple[int, list[np.ndarray], list[int], list[float]]]:
  """Collects cleared teacher episodes across ``levels`` for BC warm-start."""
  from absl import logging
  teachers = [load_policy(p) for p in teacher_paths if p.is_file()]
  episodes: list[tuple[int, list[np.ndarray], list[int], list[float]]] = []
  with bridge.accelerated_sleep():
    for lvl in levels:
      got = 0
      for try_i, temp in enumerate((0.0, 0.1, 0.2, 0.3)):
        for t_idx, teacher in enumerate(teachers):
          if got >= per_level:
            break
          bridge.reset(lvl)
          teacher.reset_memory()
          traj: list[dict[str, Any]] = []
          summary = simple_agent.run_episode(
              bridge, client=None, max_steps=max_steps, use_quicksave=False,
              student_policy=teacher, student_margin=0.0, student_temperature=temp,
              student_rng=random.Random(seed + lvl * 131 + t_idx * 17 + try_i),
              rl_trajectory_out=traj, reward_fn=ppo_reward,
          )
          if not summary.get("cleared"):
            continue
          xs, acts, rews, subs = [], [], [], []
          for st in traj:
            cf = st.get("candidate_features")
            if cf and st.get("goal") in cf:
              keys = list(cf.keys())
              xs.append(np.asarray([cf[k] for k in keys], dtype=np.float32))
              acts.append(keys.index(st["goal"]))
              rews.append(float(st.get("reward", 0.0)))
              subs.append(1)
            elif rews:
              rews[-1] += (gamma ** subs[-1]) * float(st.get("reward", 0.0))
              subs[-1] += 1
          if xs:
            rets, g = [0.0] * len(rews), 0.0
            for i in range(len(rews) - 1, -1, -1):
              g = rews[i] + (gamma ** subs[i]) * g
              rets[i] = g
            episodes.append((lvl, xs, acts, rets))
            got += 1
      logging.info("BC L%d: %d/%d cleared episodes", lvl, got, per_level)
  return episodes


def run_bc_warmstart(
    net: Any,
    opt: torch.optim.Optimizer,
    episodes: list[tuple[int, list[np.ndarray], list[int], list[float]]],
    levels: Sequence[int],
    epochs: int,
    rng: random.Random,
    bc_lr: float = 1e-3,
) -> None:
  """Runs level-balanced supervised Behavior Cloning warm-start."""
  if not episodes or epochs <= 0:
    return
  counts = {l: max(1, sum(1 for el, _, _, _ in episodes if el == l)) for l in levels}
  max_c = max(counts.values())
  bc_opt = torch.optim.AdamW(net.parameters(), lr=bc_lr, weight_decay=1e-4)
  net.train()
  for ep in range(1, epochs + 1):
    rng.shuffle(episodes)
    tot = 0.0
    for lvl, xs, acts, rets in episodes:
      logits_l, vals = net.forward_episode_segment([torch.from_numpy(x) for x in xs])
      ce = sum(
          F.cross_entropy(l.unsqueeze(0), torch.tensor([a]))
          for l, a in zip(logits_l, acts)
      ) / len(acts)
      v_loss = 0.05 * F.mse_loss(vals, torch.tensor(rets, dtype=torch.float32))
      loss = min(2.5, float(max_c) / float(counts[lvl])) * (ce + v_loss)
      bc_opt.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
      bc_opt.step()
      tot += float(ce.item())
    if ep == 1 or ep % 5 == 0 or ep == epochs:
      from absl import logging
      logging.info("BC epoch %d/%d | ce=%.4f", ep, epochs, tot / len(episodes))
  del bc_opt, opt


def ppo_update_epoch(
    net: Any,
    opt: torch.optim.Optimizer,
    segments: list[dict[str, Any]],
    *,
    ent_coef: float,
    clip_eps: float,
    vf_coef: float,
    grad_clip: float,
    rng: random.Random,
    minibatch_segs: int = 6,
    ref_net: Any | None = None,
    kl_anchor_coef: float = 0.0,
    focus_levels: frozenset[int] = frozenset(),
) -> bool:
  """Executes one minibatched PPO-Clip epoch; returns True if KL triggered stop."""
  from absl import logging
  net.train()
  rng.shuffle(segments)
  for mb_start in range(0, len(segments), minibatch_segs):
    mb = segments[mb_start : mb_start + minibatch_segs]
    total_steps = sum(len(sg["steps"]) for sg in mb)
    if total_steps <= 0:
      continue
    opt.zero_grad()
    kl_sum = 0.0
    for sg in mb:
      steps = sg["steps"]
      x_tensors = [torch.from_numpy(st["x"]) for st in steps]
      logits_l, vals = net.forward_episode_segment(x_tensors, sg["hist_prefix"])
      ref_logits_l = None
      if ref_net is not None and kl_anchor_coef > 0.0:
        with torch.no_grad():
          ref_logits_l, _ = ref_net.forward_episode_segment(x_tensors, sg["hist_prefix"])
      pg_l, ent_l, kl_ref_l = [], [], []
      for idx, (l_t, st) in enumerate(zip(logits_l, steps)):
        logp = F.log_softmax(l_t, dim=0)
        log_ratio = logp[st["action_idx"]] - st["old_logp"]
        ratio = torch.exp(log_ratio)
        kl_sum += float(((ratio - 1.0) - log_ratio).detach().item())
        adv = st["advantage"]
        pg_l.append(-torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv))
        ent_l.append(-(logp.exp() * logp).sum())
        if ref_logits_l is not None:
          ref_logp = F.log_softmax(ref_logits_l[idx], dim=0)
          kl_ref_l.append((ref_logp.exp() * (ref_logp - logp)).sum())
      rets_t = torch.tensor([st["return"] for st in steps], dtype=torch.float32)
      loss_sum = torch.stack(pg_l).sum() + vf_coef * 0.5 * F.mse_loss(vals, rets_t, reduction="sum") - ent_coef * torch.stack(ent_l).sum()
      if kl_ref_l:
        lvl_kl = (0.25 if sg.get("level") in focus_levels else 1.0) * kl_anchor_coef
        loss_sum = loss_sum + lvl_kl * torch.stack(kl_ref_l).sum()
      (loss_sum / float(total_steps)).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
    opt.step()
    if kl_sum / float(total_steps) > 0.05:
      logging.info("PPO early-stop epoch (approx_kl=%.4f)", kl_sum / float(total_steps))
      return True
  return False


def evaluate_gate_subprocess(
    model_path: str,
    levels: Sequence[int],
    *,
    episodes_per_level: int,
    max_steps: int,
    temperature: float,
    seed: int,
    min_level_clear_rate: float,
) -> GateResult:
  """Runs ``headless/eval_gate.py`` in a fresh subprocess for exact seed parity."""
  cmd = [
      sys.executable, "headless/eval_gate.py", f"--model_path={model_path}",
      f"--levels={','.join(str(l) for l in levels)}", f"--episodes_per_level={episodes_per_level}",
      f"--max_steps={max_steps}", f"--temperature={temperature}", f"--seed={seed}",
      f"--min_level_clear_rate={min_level_clear_rate}",
  ]
  proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
  raw = json.loads(proc.stdout[proc.stdout.find("{") :])
  return GateResult(
      passed=bool(raw["passed"]), per_level={int(k): v for k, v in raw["per_level"].items()},
      overall_clear_rate=float(raw["overall_clear_rate"]), avg_deaths=float(raw["avg_deaths"]),
      avg_steps=float(raw["avg_steps"]), elapsed_s=float(raw["elapsed_s"]), reason=str(raw["reason"]),
  )
