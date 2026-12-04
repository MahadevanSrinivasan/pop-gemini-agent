"""Pure-stdlib Actor-Critic + GRU policy with NumPy PPO-Clip/BPTT training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any

from pop_agent.distill_features import extract_candidate_features
from pop_agent.local_student import StudentDecision

ARCH_NAME = "ppo_actor_critic_gru"
DEFAULT_FEATURE_DIM = 30
DEFAULT_ENC1_DIM = 128
DEFAULT_ENC2_DIM = 64
DEFAULT_MEM_DIM = 32
DEFAULT_PI_HID_DIM = 32


def _sigmoid_scalar(x: float) -> float:
  if x >= 0.0:
    return 1.0 / (1.0 + math.exp(-x))
  ex = math.exp(x)
  return ex / (1.0 + ex)


def _dot_py(a: Sequence[float], b: Sequence[float]) -> float:
  acc = 0.0
  n = min(len(a), len(b))
  for i in range(n):
    ai = a[i]
    if ai != 0.0:
      acc += ai * b[i]
  return acc


def _softmax_py(logits: Mapping[str, float]) -> dict[str, float]:
  if not logits:
    return {}
  max_val = max(logits.values())
  exps = {k: math.exp(v - max_val) for k, v in logits.items()}
  total = sum(exps.values())
  if total <= 0.0:
    u = 1.0 / float(len(logits))
    return {k: u for k in logits}
  return {k: v / total for k, v in exps.items()}


class ActorCriticPolicy:
  """Recurrent candidate-scoring Actor-Critic policy.

  Architecture:
    - Candidate encoder: `D(30) -> 128 (ReLU) -> 64 (ReLU)`
    - Working memory GRU cell: `h_t = (1 - z) * h_{t-1} + z * tanh(...)` (`32` dim)
    - Policy head: `[cand_emb_64, h_t_32] (96) -> 32 (tanh) -> 1` logit per candidate
      (nonlinear interaction ensures cross-room `h_t` modulates candidate logits)
    - Value head: `[mean_pool(cand_emb_64), h_t_32] (96) -> 1` scalar `V(s_t)`

  Inference uses pure Python stdlib so the trained JSON weights run identically
  on x86 and Raspberry Pi 1 with zero third-party dependencies.
  """

  def __init__(self, weights: Mapping[str, Any]) -> None:
    """Initializes the policy from a parsed weights dictionary."""
    arch = str(weights.get("arch", "")).strip().lower()
    if arch != ARCH_NAME:
      raise ValueError(f"Unsupported architecture {arch!r}, expected {ARCH_NAME!r}")
    self.arch = arch
    self.feature_dim = int(weights.get("feature_dim", DEFAULT_FEATURE_DIM))
    self.enc1_dim = int(weights.get("enc1_dim", DEFAULT_ENC1_DIM))
    self.enc2_dim = int(weights.get("enc2_dim", DEFAULT_ENC2_DIM))
    self.mem_dim = int(weights.get("mem_dim", DEFAULT_MEM_DIM))
    self.pi_hid_dim = int(weights.get("pi_hid_dim", DEFAULT_PI_HID_DIM))

    self._w1: list[list[float]] = [
        [float(x) for x in row] for row in weights["w1"]
    ]
    self._b1: list[float] = [float(x) for x in weights["b1"]]
    self._w2: list[list[float]] = [
        [float(x) for x in row] for row in weights["w2"]
    ]
    self._b2: list[float] = [float(x) for x in weights["b2"]]
    self._w_z: list[list[float]] = [
        [float(x) for x in row] for row in weights["w_z"]
    ]
    self._b_z: list[float] = [float(x) for x in weights["b_z"]]
    self._w_h: list[list[float]] = [
        [float(x) for x in row] for row in weights["w_h"]
    ]
    self._b_h: list[float] = [float(x) for x in weights["b_h"]]
    self._w_pi1: list[list[float]] = [
        [float(x) for x in row] for row in weights["w_pi1"]
    ]
    self._b_pi1: list[float] = [float(x) for x in weights["b_pi1"]]
    self._w_pi2: list[float] = [float(x) for x in weights["w_pi2"]]
    self._w_v: list[float] = [float(x) for x in weights["w_v"]]
    self._b_v: float = float(weights["b_v"])

    self._h: list[float] = [0.0] * self.mem_dim

  @classmethod
  def init_random(
      cls,
      seed: int = 0,
      feature_dim: int = DEFAULT_FEATURE_DIM,
      enc1_dim: int = DEFAULT_ENC1_DIM,
      enc2_dim: int = DEFAULT_ENC2_DIM,
      mem_dim: int = DEFAULT_MEM_DIM,
      pi_hid_dim: int = DEFAULT_PI_HID_DIM,
  ) -> "ActorCriticPolicy":
    """Creates a randomly initialized policy with He/Xavier weights."""
    rng = random.Random(seed)
    ctx_dim = enc2_dim + mem_dim

    def _mat(rows: int, cols: int, scale: float) -> list[list[float]]:
      return [
          [rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)
      ]

    s1 = math.sqrt(2.0 / float(feature_dim))
    s2 = math.sqrt(2.0 / float(enc1_dim))
    sc = math.sqrt(1.0 / float(ctx_dim))
    sp = math.sqrt(1.0 / float(pi_hid_dim))
    weights = {
        "arch": ARCH_NAME,
        "feature_dim": feature_dim,
        "enc1_dim": enc1_dim,
        "enc2_dim": enc2_dim,
        "mem_dim": mem_dim,
        "pi_hid_dim": pi_hid_dim,
        "w1": _mat(enc1_dim, feature_dim, s1),
        "b1": [0.0] * enc1_dim,
        "w2": _mat(enc2_dim, enc1_dim, s2),
        "b2": [0.0] * enc2_dim,
        "w_z": _mat(mem_dim, ctx_dim, sc),
        "b_z": [-1.0] * mem_dim,
        "w_h": _mat(mem_dim, ctx_dim, sc),
        "b_h": [0.0] * mem_dim,
        "w_pi1": _mat(pi_hid_dim, ctx_dim, sc),
        "b_pi1": [0.0] * pi_hid_dim,
        "w_pi2": [rng.gauss(0.0, 0.05 * sp) for _ in range(pi_hid_dim)],
        "w_v": [rng.gauss(0.0, 0.05 * sc) for _ in range(ctx_dim)],
        "b_v": 0.0,
    }
    return cls(weights)

  @classmethod
  def from_file(cls, path: str | Path) -> Any:
    """Loads compact JSON weights from ``path``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
      raise ValueError(f"Invalid weights JSON in {path}")
    if str(data.get("arch", "")).strip().lower() == "causal_transformer_v1":
      from headless.transformer_policy import CausalTransformerPolicy

      return CausalTransformerPolicy.from_dict(data)
    return cls(data)

  @property
  def num_params(self) -> int:
    """Returns total trainable scalar parameter count."""
    return (
        len(self._w1) * len(self._w1[0])
        + len(self._b1)
        + len(self._w2) * len(self._w2[0])
        + len(self._b2)
        + len(self._w_z) * len(self._w_z[0])
        + len(self._b_z)
        + len(self._w_h) * len(self._w_h[0])
        + len(self._b_h)
        + len(self._w_pi1) * len(self._w_pi1[0])
        + len(self._b_pi1)
        + len(self._w_pi2)
        + len(self._w_v)
        + 1
    )

  def reset_memory(self) -> None:
    """Resets the 32-dim cross-room recurrent context vector to zeros."""
    self._h = [0.0] * self.mem_dim

  def get_hidden_state(self) -> list[float]:
    """Returns a copy of the current 32-dim recurrent context vector."""
    return list(self._h)

  def set_hidden_state(self, h: Sequence[float]) -> None:
    """Restores the 32-dim recurrent context vector."""
    if len(h) != self.mem_dim:
      raise ValueError(f"Expected hidden len {self.mem_dim}, got {len(h)}")
    self._h = [float(x) for x in h]

  def to_dict(self, decimals: int = 6) -> dict[str, Any]:
    """Serializes parameters into a compact JSON-ready dictionary."""

    def _rnd(val: Any) -> Any:
      if isinstance(val, list):
        return [_rnd(x) for x in val]
      num = round(float(val), decimals)
      return 0 if num == 0.0 else num

    return {
        "arch": self.arch,
        "feature_dim": self.feature_dim,
        "enc1_dim": self.enc1_dim,
        "enc2_dim": self.enc2_dim,
        "mem_dim": self.mem_dim,
        "pi_hid_dim": self.pi_hid_dim,
        "num_params": self.num_params,
        "w1": _rnd(self._w1),
        "b1": _rnd(self._b1),
        "w2": _rnd(self._w2),
        "b2": _rnd(self._b2),
        "w_z": _rnd(self._w_z),
        "b_z": _rnd(self._b_z),
        "w_h": _rnd(self._w_h),
        "b_h": _rnd(self._b_h),
        "w_pi1": _rnd(self._w_pi1),
        "b_pi1": _rnd(self._b_pi1),
        "w_pi2": _rnd(self._w_pi2),
        "w_v": _rnd(self._w_v),
        "b_v": _rnd(self._b_v),
    }

  def save(self, path: str | Path, decimals: int = 6) -> Path:
    """Writes compact JSON weights to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(self.to_dict(decimals=decimals), separators=(",", ":")),
        encoding="utf-8",
    )
    return out

  def forward_step_python(
      self,
      candidate_features: Mapping[str, Sequence[float]],
      *,
      update_memory: bool = True,
  ) -> tuple[dict[str, float], float, list[float]]:
    """Runs pure-Python forward pass over legal candidates.

    Args:
      candidate_features: Mapping of legal goal name to 30-dim feature vector.
      update_memory: Whether to commit the updated recurrent hidden state.

    Returns:
      Tuple of `(logits_by_goal, value_estimate, new_hidden_state)`.

    Raises:
      ValueError: If `candidate_features` is empty.
    """
    if not candidate_features:
      raise ValueError("candidate_features must be non-empty.")

    w1, b1 = self._w1, self._b1
    w2, b2 = self._w2, self._b2
    enc1_dim = self.enc1_dim
    enc2_dim = self.enc2_dim

    goals = list(candidate_features.keys())
    embs: list[list[float]] = []
    pool = [0.0] * enc2_dim
    for g in goals:
      feat = candidate_features[g]
      a1 = [0.0] * enc1_dim
      for i in range(enc1_dim):
        z1 = _dot_py(feat, w1[i]) + b1[i]
        if z1 > 0.0:
          a1[i] = z1
      emb = [0.0] * enc2_dim
      for j in range(enc2_dim):
        z2 = _dot_py(a1, w2[j]) + b2[j]
        if z2 > 0.0:
          emb[j] = z2
          pool[j] += z2
      embs.append(emb)

    inv_k = 1.0 / float(len(goals))
    for j in range(enc2_dim):
      pool[j] *= inv_k

    ctx_in = pool + self._h
    w_z, b_z = self._w_z, self._b_z
    w_h, b_h = self._w_h, self._b_h
    new_h = [0.0] * self.mem_dim
    for m in range(self.mem_dim):
      z_gate = _sigmoid_scalar(_dot_py(ctx_in, w_z[m]) + b_z[m])
      h_tilde = math.tanh(_dot_py(ctx_in, w_h[m]) + b_h[m])
      new_h[m] = (1.0 - z_gate) * self._h[m] + z_gate * h_tilde

    w_pi1, b_pi1, w_pi2 = self._w_pi1, self._b_pi1, self._w_pi2
    pi_hid_dim = self.pi_hid_dim
    h_pi_bias = [
        _dot_py(new_h, w_pi1[p][enc2_dim:]) + b_pi1[p]
        for p in range(pi_hid_dim)
    ]

    logits: dict[str, float] = {}
    for idx, g in enumerate(goals):
      emb_k = embs[idx]
      score = 0.0
      for p in range(pi_hid_dim):
        p_hid = math.tanh(_dot_py(emb_k, w_pi1[p][:enc2_dim]) + h_pi_bias[p])
        score += p_hid * w_pi2[p]
      logits[g] = score

    w_v = self._w_v
    value = (
        _dot_py(pool, w_v[:enc2_dim])
        + _dot_py(new_h, w_v[enc2_dim:])
        + self._b_v
    )
    if update_memory:
      self._h = new_h
    return logits, float(value), new_h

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
    """Selects a legal goal using pure-Python recurrent Actor-Critic inference.

    Matches `LocalStudentPolicy.decide()` so it drops directly into
    `simple_agent.run_episode()`.
    """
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
    logits, _, _ = self.forward_step_python(cand_feats, update_memory=True)
    probs = _softmax_py(logits)

    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_goal, top_p = ranked[0]
    second_p = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = float(top_p - second_p)

    chosen = top_goal
    if temperature > 0.0 and len(logits) > 1:
      scaled = {g: val / float(temperature) for g, val in logits.items()}
      sample_probs = _softmax_py(scaled)
      sampler = rng if rng is not None else random
      draw = sampler.random()
      acc = 0.0
      for g_name, p in sample_probs.items():
        acc += p
        if draw <= acc:
          chosen = g_name
          break

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return StudentDecision(
        goal=chosen,
        confidence=float(probs[chosen]),
        margin=margin,
        probs=probs,
        latency_ms=latency_ms,
    )


# ----------------------------------------------------------------------
# NumPy training helpers (imported lazily when training)
# ----------------------------------------------------------------------


@dataclass
class NumpyPolicyArrays:
  """Mutable float64 NumPy parameter arrays matching `ActorCriticPolicy`."""

  w1: Any
  b1: Any
  w2: Any
  b2: Any
  w_z: Any
  b_z: Any
  w_h: Any
  b_h: Any
  w_pi1: Any
  b_pi1: Any
  w_pi2: Any
  w_v: Any
  b_v: Any

  @classmethod
  def from_policy(cls, policy: ActorCriticPolicy) -> "NumpyPolicyArrays":
    import numpy as np

    d = policy.to_dict(decimals=12)
    return cls(
        w1=np.asarray(d["w1"], dtype=np.float64),
        b1=np.asarray(d["b1"], dtype=np.float64),
        w2=np.asarray(d["w2"], dtype=np.float64),
        b2=np.asarray(d["b2"], dtype=np.float64),
        w_z=np.asarray(d["w_z"], dtype=np.float64),
        b_z=np.asarray(d["b_z"], dtype=np.float64),
        w_h=np.asarray(d["w_h"], dtype=np.float64),
        b_h=np.asarray(d["b_h"], dtype=np.float64),
        w_pi1=np.asarray(d["w_pi1"], dtype=np.float64),
        b_pi1=np.asarray(d["b_pi1"], dtype=np.float64),
        w_pi2=np.asarray(d["w_pi2"], dtype=np.float64),
        w_v=np.asarray(d["w_v"], dtype=np.float64),
        b_v=np.asarray([float(d["b_v"])], dtype=np.float64),
    )

  def sync_to_policy(self, policy: ActorCriticPolicy) -> None:
    """Copies current NumPy parameters back into `policy`."""
    policy._w1 = self.w1.tolist()
    policy._b1 = self.b1.tolist()
    policy._w2 = self.w2.tolist()
    policy._b2 = self.b2.tolist()
    policy._w_z = self.w_z.tolist()
    policy._b_z = self.b_z.tolist()
    policy._w_h = self.w_h.tolist()
    policy._b_h = self.b_h.tolist()
    policy._w_pi1 = self.w_pi1.tolist()
    policy._b_pi1 = self.b_pi1.tolist()
    policy._w_pi2 = self.w_pi2.tolist()
    policy._w_v = self.w_v.tolist()
    policy._b_v = float(self.b_v[0])

  def as_dict(self) -> dict[str, Any]:
    return {
        "w1": self.w1,
        "b1": self.b1,
        "w2": self.w2,
        "b2": self.b2,
        "w_z": self.w_z,
        "b_z": self.b_z,
        "w_h": self.w_h,
        "b_h": self.b_h,
        "w_pi1": self.w_pi1,
        "b_pi1": self.b_pi1,
        "w_pi2": self.w_pi2,
        "w_v": self.w_v,
        "b_v": self.b_v,
    }


def forward_step_numpy(
    arrays: NumpyPolicyArrays, x: Any, h_prev: Any
) -> tuple[Any, Any, Any, dict[str, Any]]:
  """Runs one NumPy forward step and returns `(pi, log_pi, value, cache)`."""
  import numpy as np

  z1 = x @ arrays.w1.T + arrays.b1
  a1 = np.maximum(0.0, z1)
  z2 = a1 @ arrays.w2.T + arrays.b2
  emb = np.maximum(0.0, z2)
  pool = np.mean(emb, axis=0)
  ctx = np.concatenate([pool, h_prev])

  uz = ctx @ arrays.w_z.T + arrays.b_z
  z_gate = 1.0 / (1.0 + np.exp(-np.clip(uz, -40.0, 40.0)))
  uh = ctx @ arrays.w_h.T + arrays.b_h
  h_tilde = np.tanh(uh)
  h_t = (1.0 - z_gate) * h_prev + z_gate * h_tilde

  enc2_dim = arrays.w2.shape[0]
  h_pi_bias = h_t @ arrays.w_pi1[:, enc2_dim:].T + arrays.b_pi1
  u_pi = emb @ arrays.w_pi1[:, :enc2_dim].T + h_pi_bias[None, :]
  p_hid = np.tanh(u_pi)
  logits = p_hid @ arrays.w_pi2
  max_l = float(np.max(logits))
  shifted = logits - max_l
  exp_l = np.exp(shifted)
  sum_exp = float(np.sum(exp_l))
  log_pi = shifted - math.log(sum_exp)
  pi = exp_l / sum_exp
  value = (
      float(np.dot(pool, arrays.w_v[:enc2_dim]))
      + float(np.dot(h_t, arrays.w_v[enc2_dim:]))
      + float(arrays.b_v[0])
  )
  cache = {
      "x": x,
      "z1": z1,
      "a1": a1,
      "z2": z2,
      "emb": emb,
      "pool": pool,
      "h_prev": h_prev,
      "ctx": ctx,
      "z_gate": z_gate,
      "h_tilde": h_tilde,
      "h_t": h_t,
      "p_hid": p_hid,
      "logits": logits,
      "pi": pi,
      "log_pi": log_pi,
      "value": value,
  }
  return pi, log_pi, value, cache


def episode_ppo_loss_and_grads(
    arrays: NumpyPolicyArrays,
    steps: Sequence[Mapping[str, Any]],
    *,
    h_init: Any | None = None,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    ref_arrays: NumpyPolicyArrays | None = None,
    kl_beta: float = 0.0,
    loss_scale: float = 1.0,
) -> tuple[dict[str, float], dict[str, Any]]:
  """Runs sequential forward + exact BPTT for PPO-Clip over one episode.

  Args:
    arrays: Current `NumpyPolicyArrays`.
    steps: Sequence of decision dicts containing `x` (`[K, D]`), `action_idx`,
      `old_logp`, `advantage`, and `return`.
    h_init: Optional initial hidden state (`[mem_dim]`). Defaults to zeros.
    clip_eps: PPO-Clip epsilon (`0.2`).
    vf_coef: Value loss coefficient (`0.5`).
    ent_coef: Entropy bonus coefficient.
    ref_arrays: Optional fixed reference policy for KL anchoring.
    kl_beta: KL anchor coefficient pulling `pi` toward `ref_arrays`.
    loss_scale: Global multiplier (typically `1.0 / total_batch_decisions`).

  Returns:
    Tuple of `(metrics_dict, grads_dict)` matching `arrays.as_dict()` keys.
  """
  import numpy as np

  mem_dim = arrays.w_z.shape[0]
  enc2_dim = arrays.w2.shape[0]
  h_curr = (
      np.zeros((mem_dim,), dtype=np.float64)
      if h_init is None
      else np.asarray(h_init, dtype=np.float64).copy()
  )
  caches: list[dict[str, Any]] = []
  use_ref_kl = ref_arrays is not None and kl_beta > 0.0
  h_ref = h_curr.copy() if use_ref_kl else None
  ref_log_pis: list[Any] = []
  for st in steps:
    _, _, _, c = forward_step_numpy(arrays, st["x"], h_curr)
    caches.append(c)
    h_curr = c["h_t"]
    if use_ref_kl and ref_arrays is not None and h_ref is not None:
      _, ref_log_pi, _, ref_cache = forward_step_numpy(ref_arrays, st["x"], h_ref)
      ref_log_pis.append(ref_log_pi)
      h_ref = ref_cache["h_t"]

  grads = {k: np.zeros_like(v) for k, v in arrays.as_dict().items()}
  dh_next = np.zeros((mem_dim,), dtype=np.float64)

  pg_sum = 0.0
  vf_sum = 0.0
  ent_sum = 0.0
  kl_sum = 0.0
  ref_kl_sum = 0.0
  clip_frac_sum = 0.0

  for idx in range(len(steps) - 1, -1, -1):
    st = steps[idx]
    c = caches[idx]
    act = int(st["action_idx"])
    old_logp = float(st["old_logp"])
    adv = float(st["advantage"])
    ret = float(st["return"])

    pi = c["pi"]
    log_pi = c["log_pi"]
    val = float(c["value"])

    logp_a = float(log_pi[act])
    ratio = math.exp(logp_a - old_logp)
    clipped_ratio = min(max(ratio, 1.0 - clip_eps), 1.0 + clip_eps)
    s1 = ratio * adv
    s2 = clipped_ratio * adv
    pg_loss = -min(s1, s2)
    unclipped_active = s1 <= s2
    if not unclipped_active:
      clip_frac_sum += 1.0

    ent = -float(np.sum(pi * log_pi))
    vf_err = val - ret
    vf_loss = 0.5 * vf_coef * vf_err * vf_err

    pg_sum += pg_loss * loss_scale
    vf_sum += vf_loss * loss_scale
    ent_sum += ent * loss_scale
    kl_sum += (old_logp - logp_a) * loss_scale

    d_logp_a = (-adv * ratio * loss_scale) if unclipped_active else 0.0
    one_hot = np.zeros_like(pi)
    one_hot[act] = 1.0
    # d(-sum pi log pi)/d(logits) = -pi * (log_pi + ent); L_ent = -ent_coef * H
    d_logits = d_logp_a * (one_hot - pi) + (ent_coef * loss_scale) * pi * (
        log_pi + ent
    )
    if use_ref_kl:
      log_pi_ref = ref_log_pis[idx]
      diff = log_pi - log_pi_ref
      ref_kl = float(np.sum(pi * diff))
      ref_kl_sum += ref_kl * loss_scale
      d_logits = d_logits + (kl_beta * loss_scale) * pi * (diff - ref_kl)
    d_v = vf_coef * vf_err * loss_scale

    emb = c["emb"]
    h_t = c["h_t"]
    pool = c["pool"]
    p_hid = c["p_hid"]

    grads["w_pi2"] += d_logits @ p_hid
    d_p_hid = np.outer(d_logits, arrays.w_pi2)
    d_u_pi = d_p_hid * (1.0 - p_hid * p_hid)
    grads["w_pi1"][:, :enc2_dim] += d_u_pi.T @ emb
    d_u_pi_sum = np.sum(d_u_pi, axis=0)
    grads["w_pi1"][:, enc2_dim:] += np.outer(d_u_pi_sum, h_t)
    grads["b_pi1"] += d_u_pi_sum

    d_emb = d_u_pi @ arrays.w_pi1[:, :enc2_dim]
    d_h_from_pi = d_u_pi_sum @ arrays.w_pi1[:, enc2_dim:]

    grads["w_v"][:enc2_dim] += d_v * pool
    grads["w_v"][enc2_dim:] += d_v * h_t
    grads["b_v"][0] += d_v
    d_pool = d_v * arrays.w_v[:enc2_dim]

    d_h_t = dh_next + d_h_from_pi + d_v * arrays.w_v[enc2_dim:]

    z_gate = c["z_gate"]
    h_tilde = c["h_tilde"]
    h_prev = c["h_prev"]
    ctx = c["ctx"]

    d_z = d_h_t * (h_tilde - h_prev)
    d_htilde = d_h_t * z_gate
    d_uz = d_z * z_gate * (1.0 - z_gate)
    d_uh = d_htilde * (1.0 - h_tilde * h_tilde)

    grads["w_z"] += np.outer(d_uz, ctx)
    grads["b_z"] += d_uz
    grads["w_h"] += np.outer(d_uh, ctx)
    grads["b_h"] += d_uh

    d_ctx = arrays.w_z.T @ d_uz + arrays.w_h.T @ d_uh
    d_pool = d_pool + d_ctx[:enc2_dim]
    dh_next = d_h_t * (1.0 - z_gate) + d_ctx[enc2_dim:]

    k_cnt = float(emb.shape[0])
    d_emb = d_emb + (d_pool[None, :] / k_cnt)
    d_z2 = d_emb * (c["z2"] > 0.0)
    grads["w2"] += d_z2.T @ c["a1"]
    grads["b2"] += np.sum(d_z2, axis=0)

    d_a1 = d_z2 @ arrays.w2
    d_z1 = d_a1 * (c["z1"] > 0.0)
    grads["w1"] += d_z1.T @ c["x"]
    grads["b1"] += np.sum(d_z1, axis=0)

  n_steps = max(1, len(steps))
  metrics = {
      "pg_loss": pg_sum,
      "vf_loss": vf_sum,
      "entropy": ent_sum,
      "approx_kl": kl_sum,
      "ref_kl": ref_kl_sum,
      "clip_frac": clip_frac_sum / float(n_steps),
      "total_loss": pg_sum + vf_sum - ent_coef * ent_sum + (kl_beta * ref_kl_sum if use_ref_kl else 0.0),
  }
  return metrics, grads


def policy_from_dict(data: Mapping[str, Any]) -> Any:
  """Instantiates either ``ActorCriticPolicy`` or ``CausalTransformerPolicy``."""
  arch = str(data.get("arch", "")).strip().lower()
  if arch == "causal_transformer_v1":
    from headless.transformer_policy import CausalTransformerPolicy

    return CausalTransformerPolicy.from_dict(data)
  return ActorCriticPolicy(data)


def load_policy(path: str | Path) -> Any:
  """Loads a GRU or Causal Transformer policy JSON file from ``path``."""
  data = json.loads(Path(path).read_text(encoding="utf-8"))
  if not isinstance(data, Mapping):
    raise ValueError(f"Invalid weights JSON in {path}")
  return policy_from_dict(data)
