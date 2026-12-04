"""Distillation trainer and offline ablation benchmark for local student models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
import numpy as np

from pop_agent.distill_features import CANDIDATE_FEATURE_NAMES
from pop_agent.distill_features import extract_candidate_features
from pop_agent.distill_features import extract_grid_tensor
from pop_agent.distill_features import mirror_trace_record
from pop_agent.local_student import LocalStudentPolicy
from pop_agent.simple_agent import SimpleFogMap
from pop_agent.simple_agent import _DIRS
from pop_agent.simple_agent import _apply_uturn_mask
from pop_agent.simple_agent import available_goals

FEATURE_DIM = len(CANDIDATE_FEATURE_NAMES)


@dataclass
class PreparedBatch:
  """Vectorized batch of padded candidate-scoring trace records."""

  grids: np.ndarray  # (N, 16, 3, 10)
  cand_feats: np.ndarray  # (N, K, D)
  target_probs: np.ndarray  # (N, K)
  mask: np.ndarray  # (N, K) bool
  sample_weights: np.ndarray  # (N,)
  goal_names: list[list[str]]
  teacher_choices: list[str]


def compute_sample_weight(record: Mapping[str, Any]) -> float:
  """Computes distillation weight from ``s2_override`` and ``cleared`` outcome."""
  weight = 1.0
  cleared = record.get("cleared")
  if cleared is True:
    weight *= 1.5
  elif cleared is False:
    weight *= 0.5
  if bool(record.get("s2_override", False)):
    weight *= 2.0
  return weight


def load_traces(
    path: str | Path, augment: bool = False
) -> list[dict[str, Any]]:
  """Loads JSONL teacher traces and optionally adds horizontal flip mirrors."""
  records: list[dict[str, Any]] = []
  with Path(path).open("r", encoding="utf-8") as handle:
    for line in handle:
      stripped = line.strip()
      if not stripped:
        continue
      rec = json.loads(stripped)
      records.append(rec)
      if augment:
        records.append(mirror_trace_record(rec))
  return records


def augment_traces(
    records: Sequence[Mapping[str, Any]], augment: bool = True
) -> list[dict[str, Any]]:
  """Returns trace copies, optionally appending horizontal-flip mirrors."""
  out: list[dict[str, Any]] = []
  for rec in records:
    out.append(dict(rec))
    if augment:
      out.append(mirror_trace_record(rec))
  return out


def prepare_batch(records: Sequence[Mapping[str, Any]]) -> PreparedBatch:
  """Converts trace dicts into padded NumPy tensors for vectorized training."""
  if not records:
    raise ValueError("records must be non-empty.")
  n = len(records)
  goal_lists: list[list[str]] = [
      list(rec["candidate_features"].keys()) for rec in records
  ]
  k_max = max(len(gs) for gs in goal_lists)

  grids = np.zeros((n, 16, 3, 10), dtype=np.float64)
  cand_feats = np.zeros((n, k_max, FEATURE_DIM), dtype=np.float64)
  target_probs = np.zeros((n, k_max), dtype=np.float64)
  mask = np.zeros((n, k_max), dtype=bool)
  sample_weights = np.ones((n,), dtype=np.float64)
  teacher_choices: list[str] = []

  for i, rec in enumerate(records):
    grids[i] = np.asarray(rec["grid_tensor"], dtype=np.float64)
    cands = rec["candidate_features"]
    raw_probs = rec.get("teacher_probs") or {}
    t_choice = str(rec.get("teacher_choice", ""))
    teacher_choices.append(t_choice)
    sample_weights[i] = compute_sample_weight(rec)

    p_vec = np.zeros((len(goal_lists[i]),), dtype=np.float64)
    for j, g in enumerate(goal_lists[i]):
      vec_arr = np.asarray(cands[g], dtype=np.float64).ravel()
      use_n = min(FEATURE_DIM, vec_arr.shape[0])
      cand_feats[i, j, :use_n] = vec_arr[:use_n]
      mask[i, j] = True
      p_vec[j] = float(raw_probs.get(g, 0.0))
    p_sum = float(np.sum(p_vec))
    if p_sum > 0.0:
      p_vec /= p_sum
    elif t_choice in goal_lists[i]:
      p_vec[goal_lists[i].index(t_choice)] = 1.0
    else:
      p_vec[:] = 1.0 / float(len(goal_lists[i]))
    target_probs[i, : len(goal_lists[i])] = p_vec

  return PreparedBatch(
      grids=grids,
      cand_feats=cand_feats,
      target_probs=target_probs,
      mask=mask,
      sample_weights=sample_weights,
      goal_names=goal_lists,
      teacher_choices=teacher_choices,
  )


def _init_params(arch: str, rng: np.random.Generator) -> dict[str, np.ndarray]:
  """Initializes model weight tensors using He/Xavier scaling."""
  arch = arch.lower()
  if arch == "linear":
    return {
        "w": rng.normal(0.0, 0.05, size=(FEATURE_DIM,)),
        "b": np.zeros((1,), dtype=np.float64),
    }
  if arch == "mlp":
    h = 32
    return {
        "w1": rng.normal(0.0, math.sqrt(2.0 / FEATURE_DIM), size=(h, FEATURE_DIM)),
        "b1": np.zeros((h,), dtype=np.float64),
        "w2": rng.normal(0.0, math.sqrt(1.0 / h), size=(h,)),
        "b2": np.zeros((1,), dtype=np.float64),
    }
  if arch == "tile_cnn":
    return {
        "conv1_w": rng.normal(0.0, math.sqrt(2.0 / (16 * 3)), size=(12, 16, 1, 3)),
        "conv1_b": np.zeros((12,), dtype=np.float64),
        "conv2_w": rng.normal(0.0, math.sqrt(2.0 / (12 * 9)), size=(12, 12, 3, 3)),
        "conv2_b": np.zeros((12,), dtype=np.float64),
        "mlp_w1": rng.normal(
            0.0, math.sqrt(2.0 / (24 + FEATURE_DIM)), size=(24, 24 + FEATURE_DIM)
        ),
        "mlp_b1": np.zeros((24,), dtype=np.float64),
        "mlp_w2": rng.normal(0.0, math.sqrt(1.0 / 24), size=(24,)),
        "mlp_b2": np.zeros((1,), dtype=np.float64),
    }
  raise ValueError(f"Unsupported architecture: {arch!r}")


def forward_numpy(
    arch: str,
    params: Mapping[str, np.ndarray],
    grids: np.ndarray,
    cand_feats: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Runs vectorized NumPy forward pass for ``linear``, ``mlp``, or ``tile_cnn``."""
  if arch == "linear":
    logits = cand_feats @ params["w"] + params["b"][0]
    return logits, {"cand_feats": cand_feats}

  if arch == "mlp":
    z1 = cand_feats @ params["w1"].T + params["b1"]
    a1 = np.maximum(0.0, z1)
    logits = a1 @ params["w2"] + params["b2"][0]
    return logits, {"cand_feats": cand_feats, "z1": z1, "a1": a1}

  if arch == "tile_cnn":
    n, k_max, _ = cand_feats.shape
    # Conv1: (N, 16, 3, 10) -> pad=(0,1) -> (N, 12, 3, 10)
    x_pad = np.pad(grids, ((0, 0), (0, 0), (0, 0), (1, 1)))
    p1 = np.stack(
        [x_pad[:, :, :, 0:10], x_pad[:, :, :, 1:11], x_pad[:, :, :, 2:12]],
        axis=2,
    ).reshape(n, 16 * 3, 3, 10)
    w1_flat = params["conv1_w"].reshape(12, 16 * 3)
    z1 = np.einsum("oi,nihw->nohw", w1_flat, p1) + params["conv1_b"][
        None, :, None, None
    ]
    h1 = np.maximum(0.0, z1)

    # Conv2: (N, 12, 3, 10) -> pad=(1,1) -> (N, 12, 3, 10)
    h1_pad = np.pad(h1, ((0, 0), (0, 0), (1, 1), (1, 1)))
    patches2 = [
        h1_pad[:, :, kr : kr + 3, kc : kc + 10]
        for kr in range(3)
        for kc in range(3)
    ]
    p2 = np.stack(patches2, axis=2).reshape(n, 12 * 9, 3, 10)
    w2_flat = params["conv2_w"].reshape(12, 12 * 9)
    z2 = np.einsum("oi,nihw->nohw", w2_flat, p2) + params["conv2_b"][
        None, :, None, None
    ]
    h2 = np.maximum(0.0, z2)

    # Global Max + Global Mean pooling -> (N, 24)
    h2_flat = h2.reshape(n, 12, 30)
    max_idx = np.argmax(h2_flat, axis=2)
    pool_max = np.take_along_axis(h2_flat, max_idx[:, :, None], axis=2).squeeze(
        -1
    )
    pool_mean = np.mean(h2_flat, axis=2)
    room_emb = np.concatenate([pool_max, pool_mean], axis=1)

    # Branch 2 MLP: (N, K, 24 + D) -> (N, K, 24) -> (N, K)
    r_exp = np.broadcast_to(room_emb[:, None, :], (n, k_max, 24))
    f_cat = np.concatenate([r_exp, cand_feats], axis=2)
    z_mlp = f_cat @ params["mlp_w1"].T + params["mlp_b1"]
    a_mlp = np.maximum(0.0, z_mlp)
    logits = a_mlp @ params["mlp_w2"] + params["mlp_b2"][0]
    cache = {
        "p1": p1,
        "z1": z1,
        "p2": p2,
        "z2": z2,
        "max_idx": max_idx,
        "f_cat": f_cat,
        "z_mlp": z_mlp,
        "a_mlp": a_mlp,
    }
    return logits, cache

  raise ValueError(f"Unsupported architecture: {arch!r}")


def _masked_softmax_and_loss(
    logits: np.ndarray,
    target_probs: np.ndarray,
    mask: np.ndarray,
    sample_weights: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
  """Computes weighted KL-divergence loss and exact logit gradients."""
  masked = np.where(mask, logits, -1e9)
  max_l = np.max(masked, axis=1, keepdims=True)
  exps = np.where(mask, np.exp(masked - max_l), 0.0)
  sums = np.sum(exps, axis=1, keepdims=True)
  q = exps / np.maximum(sums, 1e-12)

  eps = 1e-9
  kl_per_item = np.sum(
      np.where(
          mask & (target_probs > 0.0),
          target_probs * (np.log(np.maximum(target_probs, eps)) - np.log(np.maximum(q, eps))),
          0.0,
      ),
      axis=1,
  )
  w_sum = max(1e-12, float(np.sum(sample_weights)))
  norm_w = sample_weights / w_sum
  loss = float(np.sum(norm_w * kl_per_item))
  d_logits = np.where(mask, norm_w[:, None] * (q - target_probs), 0.0)
  return loss, d_logits, q


def _backward_numpy(
    arch: str,
    params: Mapping[str, np.ndarray],
    cache: Mapping[str, Any],
    d_logits: np.ndarray,
) -> dict[str, np.ndarray]:
  """Computes exact gradients for all weights and biases."""
  if arch == "linear":
    return {
        "w": np.einsum("nk,nkd->d", d_logits, cache["cand_feats"]),
        "b": np.array([np.sum(d_logits)], dtype=np.float64),
    }

  if arch == "mlp":
    da1 = d_logits[:, :, None] * params["w2"][None, None, :]
    dz1 = da1 * (cache["z1"] > 0.0)
    return {
        "w2": np.einsum("nk,nkh->h", d_logits, cache["a1"]),
        "b2": np.array([np.sum(d_logits)], dtype=np.float64),
        "w1": np.einsum("nkh,nkd->hd", dz1, cache["cand_feats"]),
        "b1": np.sum(dz1, axis=(0, 1)),
    }

  # tile_cnn backward
  n = d_logits.shape[0]
  da_mlp = d_logits[:, :, None] * params["mlp_w2"][None, None, :]
  dz_mlp = da_mlp * (cache["z_mlp"] > 0.0)
  d_mlp_w2 = np.einsum("nk,nkh->h", d_logits, cache["a_mlp"])
  d_mlp_b2 = np.array([np.sum(d_logits)], dtype=np.float64)
  d_mlp_w1 = np.einsum("nkh,nkf->hf", dz_mlp, cache["f_cat"])
  d_mlp_b1 = np.sum(dz_mlp, axis=(0, 1))

  d_f_cat = dz_mlp @ params["mlp_w1"]
  d_room_emb = np.sum(d_f_cat[:, :, :24], axis=1)
  d_max = d_room_emb[:, :12]
  d_mean = d_room_emb[:, 12:]

  d_h2_flat = np.broadcast_to(d_mean[:, :, None] / 30.0, (n, 12, 30)).copy()
  max_idx = cache["max_idx"][:, :, None]
  cur_at_max = np.take_along_axis(d_h2_flat, max_idx, axis=2)
  np.put_along_axis(d_h2_flat, max_idx, cur_at_max + d_max[:, :, None], axis=2)
  d_h2 = d_h2_flat.reshape(n, 12, 3, 10)

  d_z2 = d_h2 * (cache["z2"] > 0.0)
  d_conv2_b = np.sum(d_z2, axis=(0, 2, 3))
  d_conv2_w = np.einsum("nohw,nihw->oi", d_z2, cache["p2"]).reshape(
      12, 12, 3, 3
  )
  w2_flat = params["conv2_w"].reshape(12, 12 * 9)
  d_p2 = np.einsum("oi,nohw->nihw", w2_flat, d_z2).reshape(
      n, 12, 3, 3, 3, 10
  )
  d_h1_pad = np.zeros((n, 12, 5, 12), dtype=np.float64)
  for kr in range(3):
    for kc in range(3):
      d_h1_pad[:, :, kr : kr + 3, kc : kc + 10] += d_p2[:, :, kr, kc, :, :]
  d_h1 = d_h1_pad[:, :, 1:4, 1:11]

  d_z1 = d_h1 * (cache["z1"] > 0.0)
  d_conv1_b = np.sum(d_z1, axis=(0, 2, 3))
  d_conv1_w = np.einsum("nohw,nihw->oi", d_z1, cache["p1"]).reshape(
      12, 16, 1, 3
  )
  return {
      "conv1_w": d_conv1_w,
      "conv1_b": d_conv1_b,
      "conv2_w": d_conv2_w,
      "conv2_b": d_conv2_b,
      "mlp_w1": d_mlp_w1,
      "mlp_b1": d_mlp_b1,
      "mlp_w2": d_mlp_w2,
      "mlp_b2": d_mlp_b2,
  }


def _round_json_value(val: Any, decimals: int = 5) -> Any:
  """Recursively rounds arrays/floats to compact JSON numbers (0 for exact zero)."""
  if isinstance(val, np.ndarray):
    return _round_json_value(val.tolist(), decimals=decimals)
  if isinstance(val, list):
    return [_round_json_value(x, decimals=decimals) for x in val]
  num = round(float(val), decimals)
  if num == 0.0:
    return 0
  return num


def export_weights_dict(
    arch: str, params: Mapping[str, np.ndarray], decimals: int = 5
) -> dict[str, Any]:
  """Serializes trained NumPy weight tensors to a compact JSON-ready dict."""
  payload: dict[str, Any] = {
      "arch": arch,
      "feature_dim": FEATURE_DIM,
  }
  if arch == "linear":
    payload["w"] = _round_json_value(params["w"], decimals=decimals)
    payload["b"] = _round_json_value(params["b"][0], decimals=decimals)
  elif arch == "mlp":
    payload["hidden_dim"] = int(params["b1"].shape[0])
    payload["w1"] = _round_json_value(params["w1"], decimals=decimals)
    payload["b1"] = _round_json_value(params["b1"], decimals=decimals)
    payload["w2"] = _round_json_value(params["w2"], decimals=decimals)
    payload["b2"] = _round_json_value(params["b2"][0], decimals=decimals)
  elif arch == "tile_cnn":
    for key in (
        "conv1_w",
        "conv1_b",
        "conv2_w",
        "conv2_b",
        "mlp_w1",
        "mlp_b1",
        "mlp_w2",
    ):
      payload[key] = _round_json_value(params[key], decimals=decimals)
    payload["mlp_b2"] = _round_json_value(params["mlp_b2"][0], decimals=decimals)
  else:
    raise ValueError(f"Unsupported architecture: {arch!r}")
  return payload


def save_weights_json(
    payload: Mapping[str, Any], out_path: str | Path
) -> int:
  """Writes compact JSON weights to ``out_path`` and returns byte size."""
  dest = Path(out_path)
  dest.parent.mkdir(parents=True, exist_ok=True)
  text = json.dumps(dict(payload), separators=(",", ":"))
  dest.write_text(text, encoding="utf-8")
  return dest.stat().st_size


def count_parameters(params: Mapping[str, np.ndarray]) -> int:
  """Counts total scalar parameters in a model dictionary."""
  return int(sum(arr.size for arr in params.values()))


def train_student_model(
    arch: str,
    train_records: Sequence[Mapping[str, Any]],
    epochs: int = 240,
    lr: float = 0.01,
    l2: float = 1e-4,
    l1: float | None = None,
    seed: int = 42,
    decimals: int = 5,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
  """Trains a local student architecture with weighted KL-divergence + AdamW."""
  arch = arch.lower()
  batch = prepare_batch(train_records)
  rng = np.random.default_rng(seed)
  params = _init_params(arch, rng)
  if l1 is None:
    l1 = 0.10 if arch == "tile_cnn" else 0.0

  m = {k: np.zeros_like(v) for k, v in params.items()}
  v = {k: np.zeros_like(v) for k, v in params.items()}
  beta1, beta2, eps = 0.9, 0.999, 1e-8

  for step in range(1, epochs + 1):
    logits, cache = forward_numpy(arch, params, batch.grids, batch.cand_feats)
    _, d_logits, _ = _masked_softmax_and_loss(
        logits, batch.target_probs, batch.mask, batch.sample_weights
    )
    grads = _backward_numpy(arch, params, cache, d_logits)

    b1_corr = 1.0 - beta1**step
    b2_corr = 1.0 - beta2**step
    # Cosine LR decay in final third for crisp convergence.
    cur_lr = lr * (
        0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, epochs)))
        if step > epochs // 2
        else 1.0
    )
    for key, arr in params.items():
      g = grads[key]
      is_weight = key.endswith("w") or key.endswith("w1") or key.endswith("w2")
      if is_weight and l2 > 0.0:
        g = g + l2 * arr
      m[key] = beta1 * m[key] + (1.0 - beta1) * g
      v[key] = beta2 * v[key] + (1.0 - beta2) * (g * g)
      m_hat = m[key] / b1_corr
      v_hat = v[key] / b2_corr
      updated = arr - cur_lr * m_hat / (np.sqrt(v_hat) + eps)
      if is_weight and l1 > 0.0:
        thresh = cur_lr * l1
        updated = np.sign(updated) * np.maximum(0.0, np.abs(updated) - thresh)
      params[key] = updated

  # Quantize exported weights to 5 decimals in-place so trainer and pure-Python
  # student evaluate identical numerical tensors.
  for key, arr in params.items():
    params[key] = np.round(arr, decimals)

  exported = export_weights_dict(arch, params, decimals=decimals)
  return params, exported


def evaluate_agreement(
    arch: str,
    params: Mapping[str, np.ndarray],
    records: Sequence[Mapping[str, Any]],
) -> float:
  """Computes top-1 agreement (%) between model predictions and ``teacher_choice``."""
  if not records:
    return 0.0
  batch = prepare_batch(records)
  logits, _ = forward_numpy(arch, params, batch.grids, batch.cand_feats)
  masked = np.where(batch.mask, logits, -1e9)
  pred_idx = np.argmax(masked, axis=1)
  matches = sum(
      1
      for i, idx in enumerate(pred_idx)
      if batch.goal_names[i][int(idx)] == batch.teacher_choices[i]
  )
  return 100.0 * float(matches) / float(len(records))


def check_inference_parity(
    arch: str,
    params: Mapping[str, np.ndarray],
    student: LocalStudentPolicy,
    records: Sequence[Mapping[str, Any]],
) -> float:
  """Returns maximum absolute logit diff between NumPy trainer and pure-Python student."""
  batch = prepare_batch(records)
  np_logits, _ = forward_numpy(arch, params, batch.grids, batch.cand_feats)
  max_diff = 0.0
  for i, rec in enumerate(records):
    py_logits = student.score_from_extracted(
        rec["grid_tensor"], rec["candidate_features"]
    )
    for j, goal in enumerate(batch.goal_names[i]):
      diff = abs(float(np_logits[i, j]) - float(py_logits[goal]))
      if diff > max_diff:
        max_diff = diff
  return max_diff


def _percentile(values: Sequence[float], pct: float) -> float:
  """Computes linear-interpolated percentile."""
  if not values:
    return 0.0
  ordered = sorted(values)
  idx = (len(ordered) - 1) * (pct / 100.0)
  lo, hi = int(idx), min(int(idx) + 1, len(ordered) - 1)
  return ordered[lo] * (1.0 - (idx - lo)) + ordered[hi] * (idx - lo)


def _room(
    grid: list[str] | None = None,
    links: dict[str, int] | None = None,
    swords: list[list[int]] | None = None,
    buttons: list[list[int]] | None = None,
    exit_doors: list[list[Any]] | None = None,
    non_exit_gates: list[list[Any]] | None = None,
    had_guard: bool = False,
    left_edge_col: str = "",
    right_edge_col: str = "",
    above_bottom_row: str = "",
    below_top_row: str = "",
) -> dict[str, Any]:
  """Builds a synthetic ``SimpleFogMap`` room fixture."""
  return {
      "deaths": 0,
      "guard_alive": had_guard,
      "had_guard": had_guard,
      "grid": grid or ["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
      "room_links": links or {"left": 0, "right": 0, "up": 0, "down": 0},
      "above_bottom_row": above_bottom_row,
      "below_top_row": below_top_row,
      "left_edge_col": left_edge_col,
      "right_edge_col": right_edge_col,
      "exit_doors": exit_doors or [],
      "non_exit_gates": non_exit_gates or [],
      "swords": swords or [],
      "had_sword": swords or [],
      "buttons": buttons or [],
  }


def _offline_worlds() -> list[dict[str, Any]]:
  """Returns diverse Level 1 + Level 2 room graph fixtures for offline ablation."""
  # Level 1 World A (train): sword left, guard right, button + exit door.
  l1_a = {
      "level": 1,
      "split": "train",
      "start_room": 1,
      "have_sword": 0,
      "hp": 3,
      "rooms": {
          1: _room(
              grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
              links={"left": 5, "right": 3, "down": 10},
          ),
          5: _room(
              grid=["WWWWWWWWWW", "....S.....", "WWWWWWWWWW"],
              links={"right": 1},
              swords=[[1, 4]],
          ),
          10: _room(
              grid=["WWWWWWWWWW", "..s.......", "WWWWWWWWWW"],
              links={"up": 1},
              above_bottom_row="..........",
          ),
          3: _room(
              grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
              links={"left": 1, "right": 9},
              had_guard=True,
          ),
          9: _room(
              grid=["WWWWWWWWWW", ".B...E....", "WWWWWWWWWW"],
              links={"left": 3},
              buttons=[[1, 1]],
              exit_doors=[[1, 5, False]],
          ),
      },
  }
  # Level 1 World B (train): closed non-exit gate + potion + switch + exit.
  l1_b = {
      "level": 1,
      "split": "train",
      "start_room": 2,
      "have_sword": 1,
      "hp": 2,
      "rooms": {
          2: _room(
              grid=["WWWWWWWWWW", "..+.......", "WWWWWWWWWW"],
              links={"left": 4, "right": 6},
          ),
          4: _room(
              grid=["WWWWWWWWWW", ".B........", "WWWWWWWWWW"],
              links={"right": 2},
              buttons=[[1, 1]],
          ),
          6: _room(
              grid=["WWWWWWWWWW", ".........G", "WWWWWWWWWW"],
              links={"left": 2, "right": 8},
              non_exit_gates=[[1, 9, False]],
              right_edge_col="WGW",
              had_guard=True,
          ),
          8: _room(
              grid=["WWWWWWWWWW", "......E...", "WWWWWWWWWW"],
              links={"left": 6},
              exit_doors=[[1, 6, False]],
          ),
      },
  }
  # Level 2 World A (train): matches test_hybrid_agent.py rm5->rm4->rm10->rm9->rm23->rm24.
  l2_a = {
      "level": 2,
      "split": "train",
      "start_room": 5,
      "have_sword": 1,
      "hp": 3,
      "rooms": {
          5: _room(links={"left": 4}, exit_doors=[[1, 2, False]]),
          4: _room(
              grid=["WWWWWWWWWW", "..._......", "WWWWWWWWWW"],
              links={"left": 9, "right": 5, "down": 10},
              had_guard=True,
          ),
          10: _room(
              grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
              links={"up": 4},
              above_bottom_row="..........",
          ),
          9: _room(
              grid=["WWWWWWWWWW", ".B........", "WWWWWWWWWW"],
              links={"right": 23, "left": 4},
              buttons=[[1, 1]],
          ),
          23: _room(
              grid=["WWWWWWWWWW", "...E......", "WWWWWWWWWW"],
              links={"left": 9, "right": 24},
              exit_doors=[[1, 3, False]],
          ),
          24: _room(links={"left": 23}),
      },
  }
  # Level 2 World B (train): large life potion H + vertical shaft + sword + guard.
  l2_b = {
      "level": 2,
      "split": "train",
      "start_room": 1,
      "have_sword": 0,
      "hp": 2,
      "rooms": {
          1: _room(
              grid=["WWWWWWWWWW", "..H.......", "WWWWWWWWWW"],
              links={"left": 7, "right": 2},
          ),
          7: _room(
              grid=["WWWWWWWWWW", "..S.......", "WWWWWWWWWW"],
              links={"right": 1},
              swords=[[1, 2]],
          ),
          2: _room(
              grid=["WWWWWWWWWW", "....c.....", "WWWWWWWWWW"],
              links={"left": 1, "right": 3},
              had_guard=True,
          ),
          3: _room(
              grid=["WWWWWWWWWW", ".B........", "WWWWWWWWWW"],
              links={"left": 2, "right": 11},
              buttons=[[1, 1]],
          ),
          11: _room(
              grid=["WWWWWWWWWW", "......E...", "WWWWWWWWWW"],
              links={"left": 3},
              exit_doors=[[1, 6, False]],
          ),
      },
  }
  # Level 2 World C (val): held-out branching Level 2 dungeon with dead-ends & gate.
  l2_val_a = {
      "level": 2,
      "split": "val",
      "start_room": 5,
      "have_sword": 0,
      "hp": 2,
      "rooms": {
          5: _room(
              grid=["WWWWWWWWWW", "....+.....", "WWWWWWWWWW"],
              links={"left": 12, "right": 6},
          ),
          12: _room(
              grid=["WWWWWWWWWW", "...S......", "WWWWWWWWWW"],
              links={"right": 5, "left": 13},
              swords=[[1, 3]],
          ),
          13: _room(
              grid=["WWWWWWWWWW", "..s.......", "WWWWWWWWWW"],
              links={"right": 12},
          ),
          6: _room(
              grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
              links={"left": 5, "right": 14, "down": 15},
              had_guard=True,
          ),
          15: _room(
              grid=["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
              links={"up": 6},
              above_bottom_row="..........",
          ),
          14: _room(
              grid=["WWWWWWWWWW", ".B........", "WWWWWWWWWW"],
              links={"left": 6, "right": 20},
              buttons=[[1, 1]],
          ),
          20: _room(
              grid=["WWWWWWWWWW", "......E...", "WWWWWWWWWW"],
              links={"left": 14, "right": 21},
              exit_doors=[[1, 6, False]],
          ),
          21: _room(links={"left": 20}),
      },
  }
  # Level 2 World D (val): held-out multi-room puzzle with closed gate + H potion.
  l2_val_b = {
      "level": 2,
      "split": "val",
      "start_room": 1,
      "have_sword": 1,
      "hp": 2,
      "rooms": {
          1: _room(
              grid=["WWWWWWWWWW", "...H......", "WWWWWWWWWW"],
              links={"left": 2, "right": 3},
          ),
          2: _room(
              grid=["WWWWWWWWWW", ".B........", "WWWWWWWWWW"],
              links={"right": 1},
              buttons=[[1, 1]],
          ),
          3: _room(
              grid=["WWWWWWWWWW", ".........G", "WWWWWWWWWW"],
              links={"left": 1, "right": 4},
              non_exit_gates=[[1, 9, False]],
              right_edge_col="WGW",
              had_guard=True,
          ),
          4: _room(
              grid=["WWWWWWWWWW", ".....E....", "WWWWWWWWWW"],
              links={"left": 3, "right": 16},
              exit_doors=[[1, 5, False]],
          ),
          16: _room(links={"left": 4}),
      },
  }
  return [l1_a, l1_b, l2_a, l2_b, l2_val_a, l2_val_b]


def _build_offline_state(
    room: int,
    info: Mapping[str, Any],
    have_sword: int,
    hp: int,
    guard_alive: bool,
    exit_open: bool,
    gate_open: bool,
    kid_col: int = 4,
) -> dict[str, Any]:
  """Synthesizes a realistic ``/state`` dict from an offline room spec."""
  grid = [str(r) for r in info["grid"]]
  gates: list[dict[str, Any]] = [
      {
          "row": int(r),
          "col": int(c),
          "type": "exit_door",
          "is_open": bool(exit_open or o),
      }
      for r, c, o in info.get("exit_doors", ())
  ] + [
      {
          "row": int(r),
          "col": int(c),
          "type": "gate",
          "is_open": bool(gate_open or o),
      }
      for r, c, o in info.get("non_exit_gates", ())
  ]
  right_edge = str(info.get("right_edge_col", ""))
  if gate_open and "G" in right_edge:
    right_edge = right_edge.replace("G", "O")
    grid = [row.replace("G", "O") for row in grid]
  guard = (
      {
          "room": room,
          "row": 1,
          "col": 6,
          "hp": 3,
          "alive": True,
      }
      if guard_alive
      else {"room": 0, "row": 0, "col": 0, "hp": 0, "alive": False}
  )
  return {
      "ok": True,
      "drawn_room": room,
      "have_sword": have_sword,
      "hitp_curr": hp,
      "hitp_max": 3,
      "kid": {"room": room, "row": 1, "col": kid_col, "alive": True},
      "guard": guard,
      "room_links": dict(info["room_links"]),
      "left_edge_col": str(info.get("left_edge_col", "")),
      "right_edge_col": right_edge,
      "above_bottom_row": str(info.get("above_bottom_row", "")),
      "below_top_row": str(info.get("below_top_row", "")),
      "grid": grid,
      "grid_overlay": grid,
      "gates": gates,
  }


def _oracle_teacher_choice(
    state: Mapping[str, Any],
    fog: SimpleFogMap,
    goals: Mapping[str, str],
    entered_from: int | None,
) -> tuple[str, bool]:
  """Zero-cheat fog-of-war oracle teacher choosing the best legal goal."""
  if "PICKUP_SWORD" in goals:
    return "PICKUP_SWORD", False
  if "FIGHT_GUARD" in goals:
    return "FIGHT_GUARD", False
  if "DRINK_POTION" in goals:
    return "DRINK_POTION", False
  if "ENTER_EXIT_DOOR" in goals:
    return "ENTER_EXIT_DOOR", False
  if "PRESS_BUTTON" in goals:
    return "PRESS_BUTTON", True
  rec_dir = fog.recommended_exit_dir(state, entered_from)
  if rec_dir and f"GO_{rec_dir}" in goals:
    return f"GO_{rec_dir}", False
  # Prefer unvisited destination if available.
  links = state.get("room_links", {})
  for g in goals:
    if g.startswith("GO_"):
      dst = int(links.get(g[3:].lower(), 0) or 0)
      if dst > 0 and dst not in fog.rooms:
        return g, False
  # Prefer non-u-turn least-visited destination.
  best_g = min(
      goals,
      key=lambda g: (
          1
          if (
              g.startswith("GO_")
              and entered_from is not None
              and int(links.get(g[3:].lower(), 0) or 0) == entered_from
          )
          else 0,
          fog.visit_counts.get(
              int(links.get(g[3:].lower(), 0) or 0), 0
          )
          if g.startswith("GO_")
          else 0,
          g,
      ),
  )
  return best_g, True


def generate_offline_traces() -> (
    tuple[list[dict[str, Any]], list[dict[str, Any]]]
):
  """Generates train and validation trace splits from offline Level 1+2 fixtures."""
  train_records: list[dict[str, Any]] = []
  val_records: list[dict[str, Any]] = []

  for world in _offline_worlds():
    level = int(world["level"])
    split = str(world["split"])
    rooms_spec = world["rooms"]
    target_bucket = train_records if split == "train" else val_records

    # Roll out multiple start/variant episodes per world for rich state coverage.
    for kid_col in (2, 4, 7):
      for failed_probe in (False, True):
        fog = SimpleFogMap()
        room = int(world["start_room"])
        have_sword = int(world["have_sword"])
        hp = int(world["hp"])
        guard_alive = {
            rm: bool(inf.get("had_guard", False))
            for rm, inf in rooms_spec.items()
        }
        exit_open = not any(inf.get("buttons") for inf in rooms_spec.values())
        gate_open = False
        entered_from: int | None = None
        cleared = False
        steps_in_room: dict[int, int] = {}

        for _ in range(30):
          info = rooms_spec[room]
          st = _build_offline_state(
              room=room,
              info=info,
              have_sword=have_sword,
              hp=hp,
              guard_alive=guard_alive[room],
              exit_open=exit_open,
              gate_open=gate_open,
              kid_col=kid_col,
          )
          if have_sword:
            st["grid"] = [r.replace("S", ".") for r in st["grid"]]
          if hp >= 3:
            st["grid"] = [
                r.replace("H", ".").replace("+", ".") for r in st["grid"]
            ]
          fog.observe(st)
          steps_in_room[room] = steps_in_room.get(room, 0) + 1
          rm_t = steps_in_room[room]

          goals = available_goals(st, fog)
          if not goals:
            break
          masked_goals = _apply_uturn_mask(dict(goals), st, fog, entered_from)
          if len(masked_goals) >= 2:
            blocked: list[str] = []
            if failed_probe and len(masked_goals) > 2:
              for cand_g in masked_goals:
                if cand_g.startswith("GO_"):
                  blocked.append(cand_g)
                  break
            teacher_goal, is_s2_override = _oracle_teacher_choice(
                st, fog, masked_goals, entered_from
            )
            probs = {
                g: (
                    0.90
                    if g == teacher_goal
                    else 0.10 / float(len(masked_goals) - 1)
                )
                for g in masked_goals
            }
            c_feats = extract_candidate_features(
                state=st,
                fog=fog,
                goals=masked_goals,
                entered_from=entered_from,
                room_turns=rm_t,
                blocked_goals=blocked,
            )
            g_tensor = extract_grid_tensor(st)
            target_bucket.append({
                "level": level,
                "room": room,
                "grid_tensor": g_tensor,
                "candidate_features": c_feats,
                "teacher_choice": teacher_goal,
                "teacher_probs": probs,
                "source": "S2" if is_s2_override else "S1",
                "s2_override": is_s2_override,
                "cleared": not failed_probe,
            })
            chosen = teacher_goal
          else:
            chosen = next(iter(masked_goals))

          if chosen == "PICKUP_SWORD":
            have_sword = 1
          elif chosen == "FIGHT_GUARD":
            guard_alive[room] = False
          elif chosen == "DRINK_POTION":
            hp = 3
          elif chosen == "PRESS_BUTTON":
            for br, bc in info.get("buttons", ()):
              fog.record_button_pressed(room, br, bc, opened_gate=True)
            exit_open = True
            gate_open = True
          elif chosen == "ENTER_EXIT_DOOR":
            cleared = True
            break
          elif chosen.startswith("GO_"):
            nxt = int(info["room_links"][chosen[3:].lower()])
            entered_from = room
            room = nxt

        # Annotate episode records if not failed_probe.
        if not failed_probe and cleared:
          for rec in target_bucket[-12:]:
            if rec["level"] == level:
              rec["cleared"] = True

  return train_records, val_records


def run_benchmark_offline(
    out_dir: str | Path = "",
    epochs: int = 240,
    augment: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
  """Runs the 3-architecture distillation ablation on offline Level 1+2 traces."""
  raw_train, val_records = generate_offline_traces()
  train_records = augment_traces(raw_train, augment=augment)
  arches = ("linear", "mlp", "tile_cnn")
  results: list[dict[str, Any]] = []

  base_dir = Path(out_dir) if out_dir else Path("/tmp/pop_distill_bench")
  base_dir.mkdir(parents=True, exist_ok=True)

  for arch in arches:
    t0 = time.perf_counter()
    params, exported = train_student_model(
        arch=arch,
        train_records=train_records,
        epochs=epochs,
        lr=0.015 if arch == "linear" else 0.008,
        seed=seed,
    )
    train_sec = time.perf_counter() - t0
    weights_path = base_dir / f"student_{arch}.json"
    size_bytes = save_weights_json(exported, weights_path)
    student = LocalStudentPolicy.from_file(weights_path)

    train_acc = evaluate_agreement(arch, params, train_records)
    val_acc = evaluate_agreement(arch, params, val_records)
    max_diff = check_inference_parity(arch, params, student, val_records)

    # Measure pure-Python inference latency across validation records.
    lats_ms: list[float] = []
    for _ in range(5):
      for rec in val_records:
        dec = student.decide_from_extracted(
            rec["grid_tensor"], rec["candidate_features"]
        )
        lats_ms.append(dec.latency_ms)

    results.append({
        "arch": arch,
        "params": count_parameters(params),
        "size_kb": round(size_bytes / 1024.0, 2),
        "train_traces": len(train_records),
        "val_traces": len(val_records),
        "train_acc_pct": round(train_acc, 1),
        "val_acc_pct": round(val_acc, 1),
        "p50_ms": round(_percentile(lats_ms, 50.0), 3),
        "p95_ms": round(_percentile(lats_ms, 95.0), 3),
        "parity_max_diff": max_diff,
        "train_sec": round(train_sec, 2),
        "weights_path": str(weights_path),
    })

  return results


def format_benchmark_table(results: Sequence[Mapping[str, Any]]) -> str:
  """Formats offline ablation results as a concise GitHub-flavored markdown table."""
  lines = [
      "| Architecture | Params | JSON Size (KB) | Train Agr (%) | Val Agr (%) | Pure-Py p50 (ms) | Pure-Py p95 (ms) | Parity Max Diff |",
      "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
  ]
  for row in results:
    lines.append(
        f"| `{row['arch']}` | {row['params']} | {row['size_kb']:.2f} | "
        f"{row['train_acc_pct']:.1f}% | {row['val_acc_pct']:.1f}% | "
        f"{row['p50_ms']:.3f} | {row['p95_ms']:.3f} | "
        f"{row['parity_max_diff']:.2e} |"
    )
  return "\n".join(lines)


def main(argv: Sequence[str]) -> None:
  """Abseil CLI entrypoint for distillation training or offline benchmark."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected arguments: {argv[1:]}")
  f = flags.FLAGS
  if f.benchmark_offline:
    results = run_benchmark_offline(
        out_dir=f.out_dir,
        epochs=f.epochs,
        augment=f.augment,
        seed=f.seed,
    )
    print(format_benchmark_table(results))
    return

  if not f.trace_in:
    raise app.UsageError(
        "Provide --trace_in=<traces.jsonl> or pass --benchmark_offline."
    )
  records = load_traces(f.trace_in, augment=f.augment)
  params, exported = train_student_model(
      arch=f.arch,
      train_records=records,
      epochs=f.epochs,
      lr=f.lr,
      l2=f.l2,
      seed=f.seed,
  )
  out_path = f.out or f"student_{f.arch}.json"
  size_bytes = save_weights_json(exported, out_path)
  student = LocalStudentPolicy.from_file(out_path)
  acc = evaluate_agreement(f.arch, params, records)
  max_diff = check_inference_parity(f.arch, params, student, records)
  logging.info(
      "Trained %s (%d params, %.2f KB): train_agreement=%.1f%%, parity_max_diff=%.2e -> %s",
      f.arch,
      count_parameters(params),
      size_bytes / 1024.0,
      acc,
      max_diff,
      out_path,
  )


if __name__ == "__main__":
  flags.DEFINE_string("trace_in", "", "Input JSONL teacher traces file.")
  flags.DEFINE_string("out", "", "Output compact JSON weights path.")
  flags.DEFINE_string(
      "out_dir", "", "Output directory for --benchmark_offline weights."
  )
  flags.DEFINE_enum(
      "arch",
      "tile_cnn",
      ["linear", "mlp", "tile_cnn"],
      "Student architecture to train.",
  )
  flags.DEFINE_integer("epochs", 240, "Training epochs.", lower_bound=1)
  flags.DEFINE_float("lr", 0.008, "AdamW learning rate.")
  flags.DEFINE_float("l2", 1e-4, "L2 weight decay.")
  flags.DEFINE_boolean(
      "augment", True, "Enable horizontal left/right flip augmentation."
  )
  flags.DEFINE_integer("seed", 42, "Deterministic random seed.")
  flags.DEFINE_boolean(
      "benchmark_offline",
      False,
      "Run 3-architecture ablation on offline Level 1+2 fixtures.",
  )
  app.run(main)
