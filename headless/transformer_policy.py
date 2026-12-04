"""Pure-NumPy Causal Transformer Actor-Critic policy for SDLPoP."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from pop_agent.distill_features import extract_candidate_features
from pop_agent.local_student import StudentDecision

ARCH_NAME = "causal_transformer_v1"
DEFAULT_FEATURE_DIM = 30
DEFAULT_D_MODEL = 64
DEFAULT_N_HEADS = 4
DEFAULT_N_LAYERS = 2
DEFAULT_D_FF = 128
DEFAULT_MAX_CONTEXT = 64

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_TOP_KEYS: tuple[str, ...] = (
    "enc_w", "enc_b", "enc_ln_w", "enc_ln_b",
    "turn_w", "turn_b", "turn_ln_w", "turn_ln_b",
    "pos_emb", "ln_f_w", "ln_f_b",
    "act1_w", "act1_b", "act2_w", "val1_w", "val1_b", "val2_w",
)
_BLOCK_KEYS: tuple[str, ...] = (
    "ln1_w", "ln1_b", "qkv_w", "qkv_b", "proj_w", "proj_b",
    "ln2_w", "ln2_b", "ff1_w", "ff1_b", "ff2_w", "ff2_b",
)


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
  """Computes tanh-approximate GELU matching ``nn.GELU(approximate='tanh')``."""
  return 0.5 * x * (1.0 + np.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))


def _layer_norm(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
  """Applies standard LayerNorm over the trailing dimension."""
  mean = np.mean(x, axis=-1, keepdims=True)
  var = np.var(x, axis=-1, keepdims=True)
  return ((x - mean) / np.sqrt(var + eps)) * w + b


def _softmax_dict(logits: Mapping[str, float]) -> dict[str, float]:
  """Computes numerically stable softmax probabilities over candidate logits."""
  if not logits:
    return {}
  max_val = max(logits.values())
  exps = {k: math.exp(v - max_val) for k, v in logits.items()}
  total = sum(exps.values())
  if total <= 0.0:
    u = 1.0 / float(len(logits))
    return {k: u for k in logits}
  return {k: val / total for k, val in exps.items()}


def _round_json(val: Any, decimals: int) -> Any:
  """Converts NumPy arrays/scalars to rounded JSON primitives."""
  if isinstance(val, np.ndarray):
    return np.round(val, decimals).tolist()
  return round(float(val), decimals)


class CausalTransformerPolicy:
  """Pure-NumPy Causal Self-Attention Actor-Critic policy (~94.2K params).

  Encodes candidate goal vectors, pools each turn into a token appended to a
  sliding context window (``max_context=64``), runs Pre-LN causal Transformer
  blocks, and scores each legal candidate jointly with the resulting context.
  """

  def __init__(self, weights: Mapping[str, Any]) -> None:
    """Initializes the policy from a parsed weights dictionary."""
    arch = str(weights.get("arch", "")).strip().lower()
    if arch != ARCH_NAME:
      raise ValueError(f"Unsupported architecture {arch!r}, expected {ARCH_NAME!r}")
    self.arch = arch
    self.feature_dim = int(weights.get("feature_dim", DEFAULT_FEATURE_DIM))
    self.d_model = int(weights.get("d_model", DEFAULT_D_MODEL))
    self.n_heads = int(weights.get("n_heads", DEFAULT_N_HEADS))
    self.n_layers = int(weights.get("n_layers", DEFAULT_N_LAYERS))
    self.d_ff = int(weights.get("d_ff", DEFAULT_D_FF))
    self.max_context = int(weights.get("max_context", DEFAULT_MAX_CONTEXT))
    if self.d_model % self.n_heads != 0:
      raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
    self.head_dim = self.d_model // self.n_heads
    self._inv_sqrt_hd = 1.0 / math.sqrt(float(self.head_dim))

    self._w: dict[str, np.ndarray] = {k: np.asarray(weights[k], dtype=np.float64) for k in _TOP_KEYS}
    self._w["act2_w"] = self._w["act2_w"].reshape(-1)
    self._w["val2_w"] = self._w["val2_w"].reshape(-1)
    self._act2_b, self._val2_b = float(weights["act2_b"]), float(weights["val2_b"])

    raw_blocks = weights["blocks"]
    if len(raw_blocks) != self.n_layers:
      raise ValueError(f"Expected {self.n_layers} blocks, got {len(raw_blocks)}")
    self._blocks: list[dict[str, np.ndarray]] = [
        {k: np.asarray(blk[k], dtype=np.float64) for k in _BLOCK_KEYS} for blk in raw_blocks
    ]
    self._causal_mask = np.triu(
        np.full((self.max_context, self.max_context), -1e9, dtype=np.float64), k=1
    )
    self._history: deque[np.ndarray] = deque(maxlen=self.max_context)
    self.last_value: float = 0.0

  @classmethod
  def init_random(
      cls, seed: int = 0, feature_dim: int = DEFAULT_FEATURE_DIM,
      d_model: int = DEFAULT_D_MODEL, n_heads: int = DEFAULT_N_HEADS,
      n_layers: int = DEFAULT_N_LAYERS, d_ff: int = DEFAULT_D_FF,
      max_context: int = DEFAULT_MAX_CONTEXT,
  ) -> "CausalTransformerPolicy":
    """Creates a randomly initialized Causal Transformer policy."""
    rng = np.random.default_rng(seed)
    mat = lambda r, c, s: rng.normal(0.0, s, size=(r, c)).tolist()
    ones, zeros = lambda n: [1.0] * n, lambda n: [0.0] * n
    s_in, s_d = math.sqrt(2.0 / feature_dim), math.sqrt(1.0 / d_model)
    s_2d, s_ff = math.sqrt(1.0 / (2 * d_model)), math.sqrt(2.0 / d_ff)
    blocks = [{
        "ln1_w": ones(d_model), "ln1_b": zeros(d_model),
        "qkv_w": mat(3 * d_model, d_model, s_d), "qkv_b": zeros(3 * d_model),
        "proj_w": mat(d_model, d_model, s_d), "proj_b": zeros(d_model),
        "ln2_w": ones(d_model), "ln2_b": zeros(d_model),
        "ff1_w": mat(d_ff, d_model, s_d), "ff1_b": zeros(d_ff),
        "ff2_w": mat(d_model, d_ff, s_ff), "ff2_b": zeros(d_model),
    } for _ in range(n_layers)]
    return cls({
        "arch": ARCH_NAME, "feature_dim": feature_dim, "d_model": d_model,
        "n_heads": n_heads, "n_layers": n_layers, "d_ff": d_ff, "max_context": max_context,
        "enc_w": mat(d_model, feature_dim, s_in), "enc_b": zeros(d_model),
        "enc_ln_w": ones(d_model), "enc_ln_b": zeros(d_model),
        "turn_w": mat(d_model, 2 * d_model, s_2d), "turn_b": zeros(d_model),
        "turn_ln_w": ones(d_model), "turn_ln_b": zeros(d_model),
        "pos_emb": mat(max_context, d_model, 0.02), "blocks": blocks,
        "ln_f_w": ones(d_model), "ln_f_b": zeros(d_model),
        "act1_w": mat(d_model, 2 * d_model, s_2d), "act1_b": zeros(d_model),
        "act2_w": rng.normal(0.0, 0.05 * s_d, size=(d_model,)).tolist(), "act2_b": 0.0,
        "val1_w": mat(d_model, d_model, s_d), "val1_b": zeros(d_model),
        "val2_w": rng.normal(0.0, 0.05 * s_d, size=(d_model,)).tolist(), "val2_b": 0.0,
    })

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> "CausalTransformerPolicy":
    """Constructs a policy from a decoded JSON dictionary."""
    return cls(data)

  @classmethod
  def from_file(cls, path: str | Path) -> "CausalTransformerPolicy":
    """Loads compact JSON weights from ``path``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
      raise ValueError(f"Invalid weights JSON in {path}")
    return cls.from_dict(data)

  @property
  def param_count(self) -> int:
    """Returns total trainable scalar parameter count."""
    total = sum(a.size for a in self._w.values()) + 2
    for blk in self._blocks:
      total += sum(a.size for a in blk.values())
    return int(total)

  @property
  def num_params(self) -> int:
    """Alias for ``param_count`` matching ``ActorCriticPolicy``."""
    return self.param_count

  def reset_memory(self) -> None:
    """Clears the sliding turn-token context history buffer."""
    self._history.clear()
    self.last_value = 0.0

  def to_dict(self, decimals: int = 8) -> dict[str, Any]:
    """Serializes parameters into a compact JSON-ready dictionary."""
    out: dict[str, Any] = {
        "arch": self.arch, "feature_dim": self.feature_dim,
        "d_model": self.d_model, "n_heads": self.n_heads,
        "n_layers": self.n_layers, "d_ff": self.d_ff,
        "max_context": self.max_context, "param_count": self.param_count,
        "blocks": [{k: _round_json(v, decimals) for k, v in b.items()} for b in self._blocks],
        "act2_b": _round_json(self._act2_b, decimals),
        "val2_b": _round_json(self._val2_b, decimals),
    }
    for k, arr in self._w.items():
      out[k] = _round_json(arr, decimals)
    return out

  def save(self, path: str | Path, decimals: int = 8) -> Path:
    """Writes compact JSON weights to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(self.to_dict(decimals=decimals), separators=(",", ":")), encoding="utf-8")
    return out

  def forward_step(
      self, candidate_features: Mapping[str, Sequence[float]], *, update_memory: bool = True
  ) -> tuple[dict[str, float], float]:
    """Runs one Causal Transformer forward step over legal candidate goals."""
    if not candidate_features:
      raise ValueError("candidate_features must be non-empty.")

    w = self._w
    goals = list(candidate_features.keys())
    x = np.asarray([candidate_features[g] for g in goals], dtype=np.float64)
    cand_emb = _gelu_tanh(_layer_norm(x @ w["enc_w"].T + w["enc_b"], w["enc_ln_w"], w["enc_ln_b"]))
    pool = np.concatenate([np.mean(cand_emb, axis=0), np.max(cand_emb, axis=0)])
    turn_tok = _gelu_tanh(_layer_norm(pool @ w["turn_w"].T + w["turn_b"], w["turn_ln_w"], w["turn_ln_b"]))

    tokens = (list(self._history) + [turn_tok])[-self.max_context:]
    if update_memory:
      self._history.append(turn_tok)

    t_len = len(tokens)
    h = np.stack(tokens, axis=0) + w["pos_emb"][:t_len]
    mask = self._causal_mask[:t_len, :t_len]

    for blk in self._blocks:
      h_n1 = _layer_norm(h, blk["ln1_w"], blk["ln1_b"])
      qkv = (h_n1 @ blk["qkv_w"].T + blk["qkv_b"]).reshape(
          t_len, 3, self.n_heads, self.head_dim
      ).transpose(1, 2, 0, 3)
      scores = (qkv[0] @ qkv[1].transpose(0, 2, 1)) * self._inv_sqrt_hd + mask
      exp_s = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
      attn = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
      ctx = (attn @ qkv[2]).transpose(1, 0, 2).reshape(t_len, self.d_model)
      h = h + (ctx @ blk["proj_w"].T + blk["proj_b"])

      h_n2 = _layer_norm(h, blk["ln2_w"], blk["ln2_b"])
      h = h + (_gelu_tanh(h_n2 @ blk["ff1_w"].T + blk["ff1_b"]) @ blk["ff2_w"].T + blk["ff2_b"])

    c_t = _layer_norm(h, w["ln_f_w"], w["ln_f_b"])[-1]
    ctx_rep = np.broadcast_to(c_t[None, :], (len(goals), self.d_model))
    act_h = _gelu_tanh(np.concatenate([cand_emb, ctx_rep], axis=-1) @ w["act1_w"].T + w["act1_b"])
    logits_arr = act_h @ w["act2_w"] + self._act2_b
    value = float(_gelu_tanh(c_t @ w["val1_w"].T + w["val1_b"]) @ w["val2_w"] + self._val2_b)
    self.last_value = value
    return {g: float(logits_arr[i]) for i, g in enumerate(goals)}, value

  def decide(
      self, state: Mapping[str, Any], fog: Any, goals: Mapping[str, str], *,
      entered_from: int | None = None, room_turns: int = 0,
      blocked_goals: Sequence[str] = (), recent_rooms: Sequence[int] = (),
      temperature: float = 0.0, rng: random.Random | None = None,
  ) -> StudentDecision:
    """Selects a legal goal using Causal Transformer Actor-Critic inference."""
    t0 = time.perf_counter()
    cand_feats = extract_candidate_features(
        state=state, fog=fog, goals=goals, entered_from=entered_from,
        room_turns=room_turns, blocked_goals=blocked_goals, recent_rooms=recent_rooms,
    )
    logits, _ = self.forward_step(cand_feats, update_memory=True)
    probs = _softmax_dict(logits)

    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_goal, top_p = ranked[0]
    second_p = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = float(top_p - second_p)

    chosen = top_goal
    if temperature > 0.0 and len(logits) > 1:
      sample_probs = _softmax_dict({g: v / float(temperature) for g, v in logits.items()})
      sampler = rng if rng is not None else random
      draw = sampler.random()
      acc = 0.0
      for g_name, p in sample_probs.items():
        acc += p
        if draw <= acc:
          chosen = g_name
          break

    return StudentDecision(
        goal=chosen, confidence=float(probs[chosen]), margin=margin,
        probs=probs, latency_ms=(time.perf_counter() - t0) * 1000.0,
    )
