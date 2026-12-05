"""Shared zero-LLM PPO rollout recording, GAE segmentation, and AdamW helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field
import math
import random
import time
from typing import Any

import numpy as np

from headless.headless_bridge import HeadlessPiBridge
from headless.ppo_policy import NumpyPolicyArrays
from headless.ppo_policy import forward_step_numpy
from pop_agent.distill_features import extract_candidate_features
from pop_agent.local_student import StudentDecision


def ppo_reward(
    *,
    new_room: bool = False,
    button_pressed: bool = False,
    sword_picked_up: bool = False,
    potion_drunk: bool = False,
    injured_healed: bool = False,
    guard_defeated: bool = False,
    cleared: bool = False,
    cycle_revisit: bool = False,
    immediate_revisit: bool = False,
    failed_or_stalled: bool = False,
    died: bool = False,
    dead_end_revisit: bool = False,
    open_exit_known_with_sword: bool = False,
) -> float:
  """Computes automatic state-only reward for one agent turn."""
  r = -0.08
  if new_room and not open_exit_known_with_sword:
    r += 1.5
  if button_pressed:
    r += 2.5
  if sword_picked_up:
    r += 2.5
  if potion_drunk:
    r += 2.5
  if injured_healed:
    r += 0.5
  if guard_defeated:
    r += 3.0
  if cleared:
    r += 25.0
  if cycle_revisit or failed_or_stalled:
    r -= 1.5
  if immediate_revisit:
    r -= 0.05
  if dead_end_revisit:
    r -= 1.0
  if died:
    r -= 5.0
  return r


@dataclass
class ArchiveCell:
  """Go-Explore frontier cell captured during training rollouts only."""

  level: int
  room: int
  row: int
  have_sword: int
  pressed_count: int
  snap: bytes
  h_t: list[float]
  fog_dict: dict[str, Any]
  visits: int = 0
  score: float = 0.0


@dataclass
class DecisionRecord:
  """Single ``K >= 2`` decision recorded during a rollout."""

  goal_keys: list[str]
  chosen_goal: str
  x: Any
  action_idx: int
  old_logp: float
  value: float
  h_prev: Any
  h_after: Any
  reward: float = 0.0
  n_sub: int = 1
  done: bool = False
  restarted_before: bool = False


@dataclass
class RolloutRecorder:
  """Wraps ``ActorCriticPolicy`` interface to log PPO tensors during rollouts."""

  arrays: NumpyPolicyArrays
  feature_dim: int
  mem_dim: int
  rng: random.Random
  archive: dict[int, dict[tuple[int, int, int, int, int], ArchiveCell]] = field(
      default_factory=dict
  )
  bridge: HeadlessPiBridge | None = None
  current_level: int = 1
  capture_archive: bool = True
  records: list[DecisionRecord] = field(default_factory=list)
  _pending_restart: bool = False
  _last_fog: Any = None

  def __post_init__(self) -> None:
    self._h = np.zeros((self.mem_dim,), dtype=np.float64)

  def maybe_archive_from_state(self, state: Mapping[str, Any]) -> None:
    """Archives current safe state if ``fog`` has been observed."""
    if self._last_fog is not None:
      self._maybe_archive_cell(state, self._last_fog, self._h)

  def reset_memory(self, h_init: Sequence[float] | None = None) -> None:
    """Resets recurrent hidden state to zeros or ``h_init``."""
    if h_init is None:
      self._h = np.zeros((self.mem_dim,), dtype=np.float64)
    else:
      self._h = np.asarray(h_init, dtype=np.float64).copy()

  def mark_restart(self) -> None:
    """Marks that a level restart occurred prior to the next decision."""
    self.reset_memory(None)
    self._pending_restart = True

  def _maybe_archive_cell(
      self, state: Mapping[str, Any], fog: Any, h_vec: Any
  ) -> None:
    if not self.capture_archive or self.bridge is None:
      return
    lvl = int(state.get("level", self.current_level) or self.current_level)
    if lvl != self.current_level:
      return
    kid = state.get("kid", {})
    if not kid.get("alive", True):
      return
    if int(kid.get("action", 0) or 0) != 0 or int(kid.get("fall_y", 0) or 0) != 0:
      return
    rm = int(state.get("drawn_room", 0) or 0)
    row = int(kid.get("row", -1))
    col = int(kid.get("col", -1))
    grid = state.get("grid", ())
    if rm <= 0 or not (0 <= row < len(grid)) or not (0 <= col < len(str(grid[row]))):
      return
    if str(grid[row])[col] in ("_", "s", "L"):
      return
    sw = int(bool(state.get("have_sword", 0)))
    pressed_n = len(getattr(fog, "pressed_buttons", ()))
    n_rooms = len(getattr(fog, "rooms", ()))
    key = (lvl, rm, row, sw, pressed_n)
    lvl_map = self.archive.setdefault(lvl, {})
    progress = float(n_rooms) + 2.5 * float(pressed_n) + 2.0 * float(sw)
    existing = lvl_map.get(key)
    if existing is None or progress > existing.score:
      snap = self.bridge.save_snapshot()
      fog_dict = fog.to_dict() if hasattr(fog, "to_dict") else {}
      lvl_map[key] = ArchiveCell(
          level=lvl,
          room=rm,
          row=row,
          have_sword=sw,
          pressed_count=pressed_n,
          snap=snap,
          h_t=h_vec.tolist(),
          fog_dict=fog_dict,
          visits=0 if existing is None else existing.visits,
          score=progress,
      )

  def decide(
      self,
      state: Mapping[str, Any],
      fog: Any,
      goals: Mapping[str, str],
      *,
      entered_from: int | None = None,
      room_turns: int = 0,
      blocked_goals: Sequence[str] = (),
      recent_rooms: Sequence[int] = (),
      temperature: float = 0.0,
      rng: random.Random | None = None,
  ) -> StudentDecision:
    """Runs NumPy forward pass and logs PPO step data."""
    t0 = time.perf_counter()
    cand_feats = extract_candidate_features(
        state=state,
        fog=fog,
        goals=goals,
        entered_from=entered_from,
        room_turns=room_turns,
        blocked_goals=blocked_goals,
        recent_rooms=recent_rooms,
    )
    goal_keys = list(cand_feats.keys())
    x = np.asarray([cand_feats[g] for g in goal_keys], dtype=np.float64)
    h_prev = self._h.copy()
    pi, log_pi, value, cache = forward_step_numpy(self.arrays, x, h_prev)
    h_after = cache["h_t"]
    self._h = h_after
    self._last_fog = fog

    self._maybe_archive_cell(state, fog, h_prev)

    probs_dict = {g: float(pi[i]) for i, g in enumerate(goal_keys)}
    ranked = sorted(probs_dict.items(), key=lambda kv: kv[1], reverse=True)
    second_p = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = float(ranked[0][1] - second_p)

    sampler = rng if rng is not None else self.rng
    if temperature > 0.0 and len(goal_keys) > 1:
      logits = cache["logits"] / float(temperature)
      logits = logits - np.max(logits)
      exps = np.exp(logits)
      sample_pi = exps / float(np.sum(exps))
      draw = sampler.random()
      acc = 0.0
      act_idx = len(goal_keys) - 1
      for i, p in enumerate(sample_pi):
        acc += float(p)
        if draw <= acc:
          act_idx = i
          break
    else:
      act_idx = int(np.argmax(pi))

    chosen_goal = goal_keys[act_idx]
    self.records.append(
        DecisionRecord(
            goal_keys=goal_keys,
            chosen_goal=chosen_goal,
            x=x,
            action_idx=act_idx,
            old_logp=float(log_pi[act_idx]),
            value=float(value),
            h_prev=h_prev,
            h_after=h_after.copy(),
            restarted_before=self._pending_restart,
        )
    )
    self._pending_restart = False
    return StudentDecision(
        goal=chosen_goal,
        confidence=float(pi[act_idx]),
        margin=margin,
        probs=probs_dict,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


class TrainingBridgeProxy:
  """Forwards calls to ``HeadlessPiBridge`` and notifies recorder on restart."""

  def __init__(
      self, bridge: HeadlessPiBridge, recorder: RolloutRecorder | None
  ) -> None:
    self._bridge = bridge
    self._recorder = recorder

  def __getattr__(self, name: str) -> Any:
    return getattr(self._bridge, name)

  def send_macro(self, macro: str) -> dict[str, Any]:
    res = self._bridge.send_macro(macro)
    if macro == "restart_level" and self._recorder is not None:
      self._recorder.mark_restart()
    return res

  def send_skill(self, skill: str, **kwargs: Any) -> dict[str, Any]:
    res = self._bridge.send_skill(skill, **kwargs)
    st = res.get("state") if isinstance(res, Mapping) else None
    if isinstance(st, Mapping) and self._recorder is not None:
      self._recorder.maybe_archive_from_state(st)
    return res


def build_bptt_segments(
    recorder: RolloutRecorder,
    rl_traj: Sequence[Mapping[str, Any]],
    *,
    gamma: float,
    gae_lambda: float,
) -> list[dict[str, Any]]:
  """Aligns forced/sprint steps into decision records and computes GAE."""
  dec_records = recorder.records
  if not dec_records or not rl_traj:
    return []

  rec_idx = 0
  last_rec: DecisionRecord | None = None
  for step in rl_traj:
    has_feats = bool(step.get("candidate_features"))
    r = float(step.get("reward", 0.0))
    done = bool(step.get("done", False))
    if has_feats:
      if rec_idx >= len(dec_records):
        break
      rec = dec_records[rec_idx]
      rec_idx += 1
      rec.reward = r
      rec.n_sub = 1
      rec.done = done
      last_rec = rec
    elif last_rec is not None and not last_rec.done:
      last_rec.reward += (gamma**last_rec.n_sub) * r
      last_rec.n_sub += 1
      if done:
        last_rec.done = True

  aligned = dec_records[:rec_idx]
  if not aligned:
    return []

  segments: list[list[DecisionRecord]] = []
  cur_seg: list[DecisionRecord] = []
  for rec in aligned:
    if rec.restarted_before and cur_seg:
      segments.append(cur_seg)
      cur_seg = []
    cur_seg.append(rec)
    if rec.done:
      segments.append(cur_seg)
      cur_seg = []
  if cur_seg:
    segments.append(cur_seg)

  out_segments: list[dict[str, Any]] = []
  for seg in segments:
    n = len(seg)
    advs = [0.0] * n
    rets = [0.0] * n
    gae = 0.0
    for i in range(n - 1, -1, -1):
      rec = seg[i]
      gamma_eff = gamma**rec.n_sub
      next_val = 0.0 if (rec.done or i + 1 >= n) else seg[i + 1].value
      non_term = 0.0 if rec.done else 1.0
      delta = rec.reward + gamma_eff * non_term * next_val - rec.value
      gae = delta + gamma_eff * gae_lambda * non_term * gae
      advs[i] = gae
      rets[i] = gae + rec.value

    step_dicts = []
    for i, rec in enumerate(seg):
      step_dicts.append({
          "x": rec.x,
          "action_idx": rec.action_idx,
          "old_logp": rec.old_logp,
          "advantage": advs[i],
          "return": rets[i],
      })
    out_segments.append({
        "h_init": seg[0].h_prev,
        "steps": step_dicts,
    })
  return out_segments


class AdamWOptimizer:
  """Decoupled AdamW optimizer for ``NumpyPolicyArrays``."""

  def __init__(
      self,
      arrays: NumpyPolicyArrays,
      *,
      lr: float = 3e-4,
      weight_decay: float = 1e-4,
      beta1: float = 0.9,
      beta2: float = 0.999,
      eps: float = 1e-8,
  ) -> None:
    self.lr = lr
    self.weight_decay = weight_decay
    self.beta1 = beta1
    self.beta2 = beta2
    self.eps = eps
    self.step_count = 0
    self.m = {k: np.zeros_like(v) for k, v in arrays.as_dict().items()}
    self.v = {k: np.zeros_like(v) for k, v in arrays.as_dict().items()}

  def step(
      self,
      arrays: NumpyPolicyArrays,
      grads: Mapping[str, Any],
      *,
      grad_clip: float = 0.5,
  ) -> float:
    """Applies one AdamW update step and returns pre-clip global grad norm."""
    params = arrays.as_dict()
    sq_sum = sum(float(np.sum(g * g)) for g in grads.values())
    total_norm = math.sqrt(sq_sum)
    clip_scale = (
        min(1.0, grad_clip / max(total_norm, 1e-12)) if grad_clip > 0.0 else 1.0
    )

    self.step_count += 1
    bc1 = 1.0 - self.beta1**self.step_count
    bc2 = 1.0 - self.beta2**self.step_count

    for name, p in params.items():
      g = grads[name] * clip_scale
      if self.weight_decay > 0.0 and p.ndim >= 2:
        p *= 1.0 - self.lr * self.weight_decay
      m_t = self.m[name]
      v_t = self.v[name]
      m_t *= self.beta1
      m_t += (1.0 - self.beta1) * g
      v_t *= self.beta2
      v_t += (1.0 - self.beta2) * (g * g)
      m_hat = m_t / bc1
      v_hat = v_t / bc2
      p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
    return total_norm
