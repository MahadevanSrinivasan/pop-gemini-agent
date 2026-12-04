"""Pure-stdlib local student inference for Prince of Persia goal selection.

Designed to run natively on Raspberry Pi 1 (Python 3.7+) with zero third-party
dependencies (no NumPy, PyTorch, or Abseil imports).
"""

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
from pop_agent.distill_features import extract_grid_tensor


@dataclass(frozen=True)
class StudentDecision:
  """Result from a single System 0 local student inference pass."""

  goal: str
  confidence: float
  margin: float
  probs: dict[str, float]
  latency_ms: float


def _softmax(logits: Mapping[str, float]) -> dict[str, float]:
  """Computes numerically stable softmax probabilities over candidate logits."""
  if not logits:
    return {}
  max_val = max(logits.values())
  exps = {k: math.exp(v - max_val) for k, v in logits.items()}
  total = sum(exps.values())
  if total <= 0.0:
    uniform = 1.0 / float(len(logits))
    return {k: uniform for k in logits}
  return {k: val / total for k, val in exps.items()}


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
  """Computes inner product between two float sequences (truncating to min len)."""
  acc = 0.0
  n = min(len(a), len(b))
  for i in range(n):
    ai = a[i]
    if ai != 0.0:
      acc += ai * b[i]
  return acc


class LocalStudentPolicy:
  """Lightweight local student scorer supporting linear, MLP, and tile CNN."""

  def __init__(self, weights: Mapping[str, Any]) -> None:
    """Initializes the student policy from a parsed weights dictionary."""
    arch = str(weights.get("arch", "")).strip().lower()
    if arch not in ("linear", "mlp", "tile_cnn"):
      raise ValueError(f"Unsupported student architecture: {arch!r}")
    self.arch = arch
    self.feature_dim = int(weights.get("feature_dim", 30))
    self._weights = dict(weights)

    if arch == "linear":
      self._w = [float(x) for x in weights["w"]]
      self._b = float(weights["b"])
    elif arch == "mlp":
      self._w1 = [[float(x) for x in row] for row in weights["w1"]]
      self._b1 = [float(x) for x in weights["b1"]]
      self._w2 = [float(x) for x in weights["w2"]]
      self._b2 = float(weights["b2"])
    else:
      self._conv1_w = [
          [[[float(x) for x in krow] for krow in ic] for ic in oc]
          for oc in weights["conv1_w"]
      ]
      self._conv1_b = [float(x) for x in weights["conv1_b"]]
      self._conv2_w = [
          [[[float(x) for x in krow] for krow in ic] for ic in oc]
          for oc in weights["conv2_w"]
      ]
      self._conv2_b = [float(x) for x in weights["conv2_b"]]
      self._mlp_w1 = [[float(x) for x in row] for row in weights["mlp_w1"]]
      self._mlp_b1 = [float(x) for x in weights["mlp_b1"]]
      self._mlp_w2 = [float(x) for x in weights["mlp_w2"]]
      self._mlp_b2 = float(weights["mlp_b2"])

  @classmethod
  def from_file(cls, path: str | Path) -> "LocalStudentPolicy":
    """Loads compact JSON student weights from ``path``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
      raise ValueError(f"Invalid weights JSON in {path}")
    return cls(data)

  def _encode_room_grid(
      self, grid_tensor: Sequence[Sequence[Sequence[float]]]
  ) -> list[float]:
    """Runs Branch 1 (2-layer 3x10 Conv2d + Global Max/Mean Pool -> 24-dim)."""
    # Layer 1: Conv2d(16 -> 12, k=(1, 3), pad=(0, 1)) + ReLU
    out1_c = len(self._conv1_w)
    in1_c = len(self._conv1_w[0])
    active_ics = [
        ic
        for ic in range(in1_c)
        if any(
            grid_tensor[ic][r][c] != 0.0
            for r in range(3)
            for c in range(10)
        )
    ]
    h1: list[list[list[float]]] = [
        [[0.0] * 10 for _ in range(3)] for _ in range(out1_c)
    ]
    for r in range(3):
      for c in range(10):
        for oc in range(out1_c):
          acc = self._conv1_b[oc]
          w_oc = self._conv1_w[oc]
          for ic in active_ics:
            row_in = grid_tensor[ic][r]
            w_ic = w_oc[ic][0]
            if c > 0:
              v0 = row_in[c - 1]
              if v0 != 0.0:
                acc += v0 * w_ic[0]
            v1 = row_in[c]
            if v1 != 0.0:
              acc += v1 * w_ic[1]
            if c < 9:
              v2 = row_in[c + 1]
              if v2 != 0.0:
                acc += v2 * w_ic[2]
          if acc > 0.0:
            h1[oc][r][c] = acc

    # Layer 2: Conv2d(12 -> 12, k=(3, 3), pad=(1, 1)) + ReLU + Global Max/Mean
    out2_c = len(self._conv2_w)
    in2_c = len(self._conv2_w[0])
    max_pool = [0.0] * out2_c
    sum_pool = [0.0] * out2_c

    for oc in range(out2_c):
      w_oc = self._conv2_w[oc]
      b_oc = self._conv2_b[oc]
      ch_max = 0.0
      ch_sum = 0.0
      for r in range(3):
        r_lo = 0 if r > 0 else 1
        r_hi = 3 if r < 2 else 2
        for c in range(10):
          c_lo = 0 if c > 0 else 1
          c_hi = 3 if c < 9 else 2
          acc = b_oc
          for ic in range(in2_c):
            h1_ic = h1[ic]
            w_ic = w_oc[ic]
            for kr in range(r_lo, r_hi):
              h1_row = h1_ic[r + kr - 1]
              w_row = w_ic[kr]
              for kc in range(c_lo, c_hi):
                val = h1_row[c + kc - 1]
                if val != 0.0:
                  acc += val * w_row[kc]
          if acc > 0.0:
            if acc > ch_max:
              ch_max = acc
            ch_sum += acc
      max_pool[oc] = ch_max
      sum_pool[oc] = ch_sum / 30.0

    return max_pool + sum_pool

  def score_from_extracted(
      self,
      grid_tensor: Sequence[Sequence[Sequence[float]]] | None,
      candidate_features: Mapping[str, Sequence[float]],
  ) -> dict[str, float]:
    """Computes raw candidate logits from pre-extracted features."""
    logits: dict[str, float] = {}
    if self.arch == "linear":
      w = self._w
      b = self._b
      for goal, feat in candidate_features.items():
        logits[goal] = _dot(feat, w) + b
      return logits

    if self.arch == "mlp":
      w1 = self._w1
      b1 = self._b1
      w2 = self._w2
      b2 = self._b2
      h_dim = len(b1)
      for goal, feat in candidate_features.items():
        out = b2
        for h in range(h_dim):
          z = _dot(feat, w1[h]) + b1[h]
          if z > 0.0:
            out += z * w2[h]
        logits[goal] = out
      return logits

    if grid_tensor is None:
      raise ValueError("grid_tensor is required for 'tile_cnn' architecture.")
    room_emb = self._encode_room_grid(grid_tensor)
    emb_dim = len(room_emb)
    mlp_w1 = self._mlp_w1
    mlp_b1 = self._mlp_b1
    mlp_w2 = self._mlp_w2
    mlp_b2 = self._mlp_b2
    h_dim = len(mlp_b1)
    # Precompute Branch 1 contribution to MLP hidden layer once per turn.
    room_bias = [
        mlp_b1[h] + _dot(room_emb, mlp_w1[h][:emb_dim]) for h in range(h_dim)
    ]
    for goal, feat in candidate_features.items():
      out = mlp_b2
      for h in range(h_dim):
        z = room_bias[h] + _dot(feat, mlp_w1[h][emb_dim:])
        if z > 0.0:
          out += z * mlp_w2[h]
      logits[goal] = out
    return logits

  def decide_from_extracted(
      self,
      grid_tensor: Sequence[Sequence[Sequence[float]]] | None,
      candidate_features: Mapping[str, Sequence[float]],
      temperature: float = 0.0,
      rng: random.Random | None = None,
  ) -> StudentDecision:
    """Runs inference on pre-extracted features and returns ``StudentDecision``.

    Args:
      grid_tensor: Optional 16x3x10 grid tensor (required for ``tile_cnn``).
      candidate_features: Mapping of legal goal name to feature vector.
      temperature: Softmax sampling temperature; ``<= 0.0`` uses greedy argmax.
      rng: Optional ``random.Random`` instance for deterministic sampling.

    Returns:
      ``StudentDecision`` with chosen goal, probability, margin, and latency.
    """
    if not candidate_features:
      raise ValueError("candidate_features must be non-empty.")
    t0 = time.perf_counter()
    if len(candidate_features) == 1:
      only_goal = next(iter(candidate_features))
      lat_ms = (time.perf_counter() - t0) * 1000.0
      return StudentDecision(
          goal=only_goal,
          confidence=1.0,
          margin=1.0,
          probs={only_goal: 1.0},
          latency_ms=lat_ms,
      )
    logits = self.score_from_extracted(grid_tensor, candidate_features)
    if temperature > 0.0:
      scaled = {k: v / temperature for k, v in logits.items()}
      probs = _softmax(scaled)
      ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
      top2_prob = ranked[1][1] if len(ranked) > 1 else 0.0
      margin = ranked[0][1] - top2_prob
      u = rng.random() if rng is not None else random.random()
      cdf = 0.0
      chosen_goal = ranked[-1][0]
      for g, p in probs.items():
        cdf += p
        if u <= cdf:
          chosen_goal = g
          break
      chosen_prob = probs[chosen_goal]
    else:
      probs = _softmax(logits)
      ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
      chosen_goal, chosen_prob = ranked[0]
      top2_prob = ranked[1][1] if len(ranked) > 1 else 0.0
      margin = chosen_prob - top2_prob
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return StudentDecision(
        goal=chosen_goal,
        confidence=chosen_prob,
        margin=margin,
        probs=probs,
        latency_ms=lat_ms,
    )

  def score_candidates(
      self,
      state: Mapping[str, Any],
      fog: Any,
      goals: Mapping[str, str],
      entered_from: int | None = None,
      room_turns: int = 0,
      blocked_goals: Sequence[str] = (),
      recent_rooms: Sequence[int] = (),
  ) -> dict[str, float]:
    """Extracts features and returns raw logits for all legal goals."""
    cand_feats = extract_candidate_features(
        state=state,
        fog=fog,
        goals=goals,
        entered_from=entered_from,
        room_turns=room_turns,
        blocked_goals=blocked_goals,
        recent_rooms=recent_rooms,
    )
    grid_tensor = (
        extract_grid_tensor(state) if self.arch == "tile_cnn" else None
    )
    return self.score_from_extracted(grid_tensor, cand_feats)

  def decide(
      self,
      state: Mapping[str, Any],
      fog: Any,
      goals: Mapping[str, str],
      entered_from: int | None = None,
      room_turns: int = 0,
      blocked_goals: Sequence[str] = (),
      recent_rooms: Sequence[int] = (),
      temperature: float = 0.0,
      rng: random.Random | None = None,
  ) -> StudentDecision:
    """Scores legal candidate goals and returns a ``StudentDecision``."""
    if not goals:
      raise ValueError("goals must be non-empty.")
    t0 = time.perf_counter()
    if len(goals) == 1:
      only_goal = next(iter(goals))
      lat_ms = (time.perf_counter() - t0) * 1000.0
      return StudentDecision(
          goal=only_goal,
          confidence=1.0,
          margin=1.0,
          probs={only_goal: 1.0},
          latency_ms=lat_ms,
      )
    cand_feats = extract_candidate_features(
        state=state,
        fog=fog,
        goals=goals,
        entered_from=entered_from,
        room_turns=room_turns,
        blocked_goals=blocked_goals,
        recent_rooms=recent_rooms,
    )
    grid_tensor = (
        extract_grid_tensor(state) if self.arch == "tile_cnn" else None
    )
    decision = self.decide_from_extracted(
        grid_tensor, cand_feats, temperature=temperature, rng=rng
    )
    total_lat_ms = (time.perf_counter() - t0) * 1000.0
    return StudentDecision(
        goal=decision.goal,
        confidence=decision.confidence,
        margin=decision.margin,
        probs=decision.probs,
        latency_ms=total_lat_ms,
    )
