"""Zero-LLM PPO-Clip + GAE + Go-Explore multi-level trainer over HeadlessPiBridge."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
import numpy as np

from headless.headless_bridge import HeadlessPiBridge
from headless.ppo_policy import (
    ActorCriticPolicy,
    NumpyPolicyArrays,
    episode_ppo_loss_and_grads,
)
from headless.ppo_rollout import (
    AdamWOptimizer,
    ArchiveCell,
    RolloutRecorder,
    TrainingBridgeProxy as _TrainingBridgeProxy,
    build_bptt_segments as _build_bptt_segments,
    ppo_reward,
)
from pop_agent import simple_agent

FLAGS = flags.FLAGS

flags.DEFINE_string(
    "levels",
    "1,2,3",
    "Comma-separated SDLPoP levels to train and evaluate on.",
)
flags.DEFINE_integer(
    "iterations",
    40,
    "Number of PPO update iterations.",
    lower_bound=1,
)
flags.DEFINE_integer(
    "episodes_per_batch",
    9,
    "Number of rollout episodes collected per PPO iteration.",
    lower_bound=1,
)
flags.DEFINE_integer(
    "max_steps",
    220,
    "Maximum motor steps per rollout or evaluation episode.",
    lower_bound=10,
)
flags.DEFINE_integer(
    "ppo_epochs",
    5,
    "Number of PPO optimization epochs per batch.",
    lower_bound=1,
)
flags.DEFINE_integer(
    "minibatch_segs",
    6,
    "Number of trajectory segments per PPO mini-batch optimizer step.",
    lower_bound=1,
)
flags.DEFINE_float("lr", 4e-4, "AdamW learning rate.")
flags.DEFINE_float("weight_decay", 1e-4, "AdamW decoupled weight decay.")
flags.DEFINE_float("gamma", 0.98, "Discount factor.")
flags.DEFINE_float("gae_lambda", 0.95, "GAE lambda.")
flags.DEFINE_float("clip_eps", 0.2, "PPO-Clip epsilon.")
flags.DEFINE_float("vf_coef", 0.5, "Value loss coefficient.")
flags.DEFINE_float("ent_start", 0.02, "Initial entropy bonus coefficient.")
flags.DEFINE_float("ent_end", 0.005, "Final entropy bonus coefficient.")
flags.DEFINE_float("grad_clip", 0.5, "Global L2 gradient norm clip.")
flags.DEFINE_float(
    "rollout_temp",
    0.8,
    "Sampling temperature during training rollouts.",
)
flags.DEFINE_float(
    "go_explore_prob",
    0.25,
    "Probability of launching a training rollout from a Go-Explore cell on "
    "uncleared levels.",
)
flags.DEFINE_integer(
    "eval_every",
    5,
    "Evaluate blank-slate 3-of-3 across levels every N iterations.",
    lower_bound=1,
)
flags.DEFINE_integer(
    "eval_runs",
    3,
    "Blank-slate evaluation runs per level.",
    lower_bound=1,
)
flags.DEFINE_float(
    "eval_temp",
    0.0,
    "Evaluation sampling temperature (0.0 for deterministic greedy eval).",
)
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_string(
    "out_model",
    "models/pop_ppo_l123.json",
    "Output path for the best trained model JSON.",
)
flags.DEFINE_string(
    "init_model",
    "",
    "Optional existing ActorCriticPolicy JSON to warm-start training.",
)
flags.DEFINE_boolean(
    "eval_only",
    False,
    "If True, skip training and run strict zero-cheat evaluation only.",
)
flags.DEFINE_boolean(
    "balanced_levels",
    False,
    "If True, sample all levels equally round-robin every batch.",
)


def _sample_archive_cell(
    archive: Mapping[int, Mapping[tuple[int, int, int, int, int], ArchiveCell]],
    level: int,
    rng: random.Random,
) -> ArchiveCell | None:
  lvl_map = archive.get(level)
  if not lvl_map:
    return None
  cells = list(lvl_map.values())
  weights = [
      (1.0 + max(0.0, c.score)) / math.sqrt(float(c.visits + 1)) for c in cells
  ]
  total = sum(weights)
  draw = rng.random() * total
  acc = 0.0
  for c, w in zip(cells, weights):
    acc += w
    if draw <= acc:
      c.visits += 1
      return c
  cells[-1].visits += 1
  return cells[-1]


def evaluate_model(
    policy: ActorCriticPolicy,
    levels: Sequence[int],
    *,
    runs_per_level: int = 3,
    max_steps: int = 180,
    bridge: HeadlessPiBridge | None = None,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[int, dict[str, Any]]:
  """Runs strict zero-cheat, blank-slate evaluation across `levels`.

  Every run resets `bridge.reset(level)`, uses a fresh empty `SimpleFogMap`,
  `use_quicksave=False`, zero snapshots, zero LLMs.
  """
  own_bridge = bridge is None
  active_bridge = bridge if bridge is not None else HeadlessPiBridge(start_level=1)
  results: dict[int, dict[str, Any]] = {}
  try:
    with active_bridge.accelerated_sleep():
      for lvl in levels:
        clears = 0
        steps_list: list[int] = []
        deaths_list: list[int] = []
        wall_list: list[float] = []
        rooms_list: list[int] = []
        for ep_idx in range(runs_per_level):
          ep_rng = (
              random.Random(int(seed) + lvl * 1009 + ep_idx)
              if temperature > 0.0
              else None
          )
          active_bridge.reset(lvl)
          policy.reset_memory()
          t0 = time.perf_counter()
          summary = simple_agent.run_episode(
              active_bridge,
              client=None,
              max_steps=max_steps,
              use_quicksave=False,
              student_policy=policy,
              student_margin=0.0,
              student_temperature=temperature,
              student_rng=ep_rng,
              adaptive_temp=True,
          )
          wall = time.perf_counter() - t0
          clears += int(bool(summary.get("cleared")))
          steps_list.append(int(summary.get("motor_steps", 0)))
          deaths_list.append(int(summary.get("deaths", 0)))
          wall_list.append(wall)
          rooms_list.append(len(summary.get("visited_rooms", ())))
        results[lvl] = {
            "level": lvl,
            "clears": clears,
            "runs": runs_per_level,
            "clear_rate": clears / float(runs_per_level),
            "avg_steps": sum(steps_list) / float(runs_per_level),
            "avg_deaths": sum(deaths_list) / float(runs_per_level),
            "avg_wall_sec": sum(wall_list) / float(runs_per_level),
            "avg_rooms": sum(rooms_list) / float(runs_per_level),
        }
  finally:
    if own_bridge:
      active_bridge.close()
  return results


def _selection_score(
    eval_res: Mapping[int, Mapping[str, Any]],
) -> tuple[int, int, int, float, float, float]:
  """Scores an evaluation dict: prioritize all-levels passing, then clear rate."""
  all_full = int(all(v["clears"] == v["runs"] for v in eval_res.values()))
  all_gate = int(all(v["clear_rate"] >= 0.66 - 1e-9 for v in eval_res.values()))
  n_cleared = sum(1 for v in eval_res.values() if v["clears"] > 0)
  mean_rate = sum(v["clear_rate"] for v in eval_res.values()) / max(
      1, len(eval_res)
  )
  neg_deaths = -sum(v["avg_deaths"] for v in eval_res.values())
  neg_steps = -sum(v["avg_steps"] for v in eval_res.values())
  return (all_full, all_gate, n_cleared, mean_rate, neg_deaths, neg_steps)


def train_ppo(
    *,
    levels: Sequence[int],
    iterations: int,
    episodes_per_batch: int,
    max_steps: int,
    ppo_epochs: int,
    minibatch_segs: int = 3,
    lr: float,
    weight_decay: float,
    gamma: float,
    gae_lambda: float,
    clip_eps: float,
    vf_coef: float,
    ent_start: float,
    ent_end: float,
    grad_clip: float,
    rollout_temp: float,
    go_explore_prob: float,
    eval_every: int,
    eval_runs: int,
    eval_temp: float = 0.0,
    seed: int,
    out_model: str | Path,
    init_model: str | Path = "",
    balanced_levels: bool = False,
) -> dict[str, Any]:
  """Trains a single recurrent `ActorCriticPolicy` across `levels` via PPO."""
  rng = random.Random(seed)
  policy = (
      ActorCriticPolicy.from_file(init_model)
      if init_model
      else ActorCriticPolicy.init_random(seed=seed)
  )
  arrays = NumpyPolicyArrays.from_policy(policy)
  optimizer = AdamWOptimizer(
      arrays, lr=lr, weight_decay=weight_decay
  )

  bridge = HeadlessPiBridge(start_level=levels[0])
  archive: dict[int, dict[tuple[int, int, int, int, int], ArchiveCell]] = {}
  recent_clear_rate: dict[int, float] = {lvl: 0.0 for lvl in levels}

  best_score: tuple[int, int, int, float, float, float] | None = None
  best_eval: dict[int, dict[str, Any]] = {}
  history: list[dict[str, Any]] = []
  out_path = Path(out_model)

  try:
    with bridge.accelerated_sleep(), tempfile.TemporaryDirectory() as td:
      fog_tmp = Path(td) / "go_explore_fog.json"
      for it in range(1, iterations + 1):
        frac = float(it - 1) / float(max(1, iterations - 1))
        ent_coef = ent_start + frac * (ent_end - ent_start)

        segments: list[dict[str, Any]] = []
        batch_rewards: list[float] = []
        lvl_clears = {lvl: 0 for lvl in levels}
        lvl_counts = {lvl: 0 for lvl in levels}

        base_slots = min(
            episodes_per_batch,
            len(levels) * max(1, episodes_per_batch // (2 * max(1, len(levels)))),
        )
        for ep_idx in range(episodes_per_batch):
          # Ensure equal baseline coverage for every level before adding extra
          # rollouts for uncleared levels.
          uncleared = [
              lvl for lvl in levels if recent_clear_rate.get(lvl, 0.0) < 1.0
          ]
          if balanced_levels or ep_idx < base_slots:
            lvl = levels[ep_idx % len(levels)]
          elif uncleared:
            lvl = uncleared[(ep_idx - base_slots) % len(uncleared)]
          else:
            lvl = levels[ep_idx % len(levels)]
          lvl_counts[lvl] += 1

          use_archive = (
              recent_clear_rate.get(lvl, 0.0) < 0.99
              and bool(archive.get(lvl))
              and rng.random() < go_explore_prob
          )
          recorder = RolloutRecorder(
              arrays=arrays,
              feature_dim=policy.feature_dim,
              mem_dim=policy.mem_dim,
              rng=rng,
              archive=archive,
              bridge=bridge,
              current_level=lvl,
              capture_archive=True,
          )
          mem_arg = ""
          ep_max_steps = max_steps
          if use_archive:
            cell = _sample_archive_cell(archive, lvl, rng)
            if cell is not None:
              bridge.reset(lvl)
              bridge.load_snapshot(cell.snap)
              recorder.reset_memory(cell.h_t)
              if cell.fog_dict:
                fog_tmp.write_text(json.dumps(cell.fog_dict), encoding="utf-8")
                mem_arg = str(fog_tmp)
              ep_max_steps = min(max_steps, 100)
          if not mem_arg:
            bridge.reset(lvl)
            recorder.reset_memory(None)

          proxy = _TrainingBridgeProxy(bridge, recorder)
          traj: list[dict[str, Any]] = []
          ep_temp = 0.25 if ep_idx < len(levels) else rollout_temp
          summary = simple_agent.run_episode(
              proxy,
              client=None,
              max_steps=ep_max_steps,
              memory_path=mem_arg,
              use_quicksave=False,
              student_policy=recorder,
              student_margin=0.0,
              student_temperature=ep_temp,
              student_rng=rng,
              rl_trajectory_out=traj,
              reward_fn=ppo_reward,
          )
          if summary.get("cleared"):
            lvl_clears[lvl] += 1
          ep_r = sum(float(step.get("reward", 0.0)) for step in traj)
          batch_rewards.append(ep_r)
          segments.extend(
              _build_bptt_segments(
                  recorder, traj, gamma=gamma, gae_lambda=gae_lambda
              )
          )

        for lvl in levels:
          if lvl_counts[lvl] > 0:
            rate = lvl_clears[lvl] / float(lvl_counts[lvl])
            recent_clear_rate[lvl] = 0.6 * recent_clear_rate[lvl] + 0.4 * rate

        all_advs = np.asarray(
            [st["advantage"] for seg in segments for st in seg["steps"]],
            dtype=np.float64,
        )
        total_decisions = int(all_advs.size)
        if total_decisions > 1:
          adv_mean = float(np.mean(all_advs))
          adv_std = float(np.std(all_advs))
          denom = max(adv_std, 1e-6)
          for seg in segments:
            for st in seg["steps"]:
              st["advantage"] = (st["advantage"] - adv_mean) / denom

        epoch_metrics: dict[str, float] = {}
        if total_decisions > 0 and segments:
          seg_indices = list(range(len(segments)))
          stop_early = False
          for ep_i in range(ppo_epochs):
            rng.shuffle(seg_indices)
            m_acc = {
                "pg_loss": 0.0,
                "vf_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_frac": 0.0,
                "total_loss": 0.0,
            }
            mb_count = 0
            for mb_start in range(0, len(seg_indices), minibatch_segs):
              mb_ids = seg_indices[mb_start : mb_start + minibatch_segs]
              mb_decs = sum(len(segments[idx]["steps"]) for idx in mb_ids)
              if mb_decs <= 0:
                continue
              inv_mb = 1.0 / float(mb_decs)
              grad_acc = {k: np.zeros_like(v) for k, v in arrays.as_dict().items()}
              mb_m = {k: 0.0 for k in m_acc}
              for idx in mb_ids:
                seg = segments[idx]
                m_seg, g_seg = episode_ppo_loss_and_grads(
                    arrays,
                    seg["steps"],
                    h_init=seg["h_init"],
                    clip_eps=clip_eps,
                    vf_coef=vf_coef,
                    ent_coef=ent_coef,
                    loss_scale=inv_mb,
                )
                for k in grad_acc:
                  grad_acc[k] += g_seg[k]
                for k in mb_m:
                  mb_m[k] += m_seg[k]
              mb_m["clip_frac"] /= float(len(mb_ids))
              grad_norm = optimizer.step(arrays, grad_acc, grad_clip=grad_clip)
              for k in m_acc:
                m_acc[k] += mb_m[k]
              mb_count += 1
              if ep_i > 0 and mb_m["approx_kl"] > 0.06:
                stop_early = True
                break
            if mb_count > 0:
              for k in m_acc:
                m_acc[k] /= float(mb_count)
              m_acc["grad_norm"] = grad_norm
              epoch_metrics = m_acc
            if stop_early:
              logging.info(
                  "Iter %d early-stop PPO epoch %d (approx_kl=%.4f)",
                  it,
                  ep_i,
                  m_acc["approx_kl"],
              )
              break

        arrays.sync_to_policy(policy)
        mean_r = sum(batch_rewards) / float(max(1, len(batch_rewards)))
        archive_sizes = {lvl: len(archive.get(lvl, ())) for lvl in levels}
        it_log = {
            "iter": it,
            "mean_reward": round(mean_r, 3),
            "decisions": total_decisions,
            "pg_loss": round(epoch_metrics.get("pg_loss", 0.0), 4),
            "vf_loss": round(epoch_metrics.get("vf_loss", 0.0), 4),
            "entropy": round(epoch_metrics.get("entropy", 0.0), 4),
            "approx_kl": round(epoch_metrics.get("approx_kl", 0.0), 4),
            "train_clears": {k: lvl_clears[k] for k in levels},
            "archive_cells": archive_sizes,
        }

        if it % eval_every == 0 or it == iterations:
          eval_res = evaluate_model(
              policy,
              levels,
              runs_per_level=eval_runs,
              max_steps=max_steps,
              bridge=bridge,
              temperature=eval_temp,
              seed=seed,
          )
          score = _selection_score(eval_res)
          it_log["eval"] = eval_res
          if best_score is None or score > best_score:
            best_score = score
            best_eval = eval_res
            policy.save(out_path)
            best_str = {
                l: (
                    f"{v['clears']}/{v['runs']} "
                    f"(s={v['avg_steps']:.1f}, d={v['avg_deaths']:.1f}, "
                    f"rm={v['avg_rooms']:.1f})"
                )
                for l, v in eval_res.items()
            }
            logging.info("Iter %d NEW BEST saved to %s: %s", it, out_path, best_str)
            print(f"[EVAL] Iter {it} NEW BEST -> {best_str}", flush=True)
          else:
            eval_str = {
                l: (
                    f"{v['clears']}/{v['runs']} "
                    f"(s={v['avg_steps']:.1f}, d={v['avg_deaths']:.1f}, "
                    f"rm={v['avg_rooms']:.1f})"
                )
                for l, v in eval_res.items()
            }
            print(f"[EVAL] Iter {it} -> {eval_str}", flush=True)
        history.append(it_log)
        iter_msg = (
            f"Iter {it}/{iterations} | R={mean_r:.2f} | dec={total_decisions} | "
            f"ent={epoch_metrics.get('entropy', 0.0):.3f} | "
            f"kl={epoch_metrics.get('approx_kl', 0.0):.4f} | "
            f"clr={lvl_clears} | arch={archive_sizes}"
        )
        logging.info("%s", iter_msg)
        print(iter_msg, flush=True)
        if best_score is not None and best_score[0] == 1 and best_score[-2] >= -2.0:
          logging.info(
              "All levels cleared %d/%d cleanly (total avg deaths=%.2f) at iter %d!",
              eval_runs,
              eval_runs,
              -best_score[-2],
              it,
          )
          break
  finally:
    bridge.close()

  # Reload best saved policy and run final strict evaluation.
  if out_path.is_file():
    best_policy = ActorCriticPolicy.from_file(out_path)
    final_eval = evaluate_model(
        best_policy,
        levels,
        runs_per_level=eval_runs,
        max_steps=max_steps,
        temperature=eval_temp,
        seed=seed,
    )
    size_kb = out_path.stat().st_size / 1024.0
    num_params = best_policy.num_params
  else:
    policy.save(out_path)
    final_eval = best_eval
    size_kb = out_path.stat().st_size / 1024.0
    num_params = policy.num_params

  return {
      "model_path": str(out_path),
      "num_params": num_params,
      "model_size_kb": round(size_kb, 2),
      "final_eval": final_eval,
      "history": history,
  }


def main(argv: Sequence[str]) -> None:
  """Abseil CLI entrypoint for headless PPO training & evaluation."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected arguments: {argv[1:]}")
  f = flags.FLAGS
  levels = [int(x.strip()) for x in f.levels.split(",") if x.strip()]
  if not levels:
    raise app.UsageError("--levels must contain at least one level.")

  if f.eval_only:
    model_path = f.init_model or f.out_model
    policy = ActorCriticPolicy.from_file(model_path)
    res = evaluate_model(
        policy,
        levels,
        runs_per_level=f.eval_runs,
        max_steps=f.max_steps,
        temperature=f.eval_temp,
        seed=f.seed,
    )
    out = {
        "model_path": model_path,
        "num_params": policy.num_params,
        "model_size_kb": round(Path(model_path).stat().st_size / 1024.0, 2),
        "final_eval": res,
    }
    print(json.dumps(out, indent=2))
    return

  report = train_ppo(
      levels=levels,
      iterations=f.iterations,
      episodes_per_batch=f.episodes_per_batch,
      max_steps=f.max_steps,
      ppo_epochs=f.ppo_epochs,
      minibatch_segs=f.minibatch_segs,
      lr=f.lr,
      weight_decay=f.weight_decay,
      gamma=f.gamma,
      gae_lambda=f.gae_lambda,
      clip_eps=f.clip_eps,
      vf_coef=f.vf_coef,
      ent_start=f.ent_start,
      ent_end=f.ent_end,
      grad_clip=f.grad_clip,
      rollout_temp=f.rollout_temp,
      go_explore_prob=f.go_explore_prob,
      eval_every=f.eval_every,
      eval_runs=f.eval_runs,
      eval_temp=f.eval_temp,
      seed=f.seed,
      out_model=f.out_model,
      init_model=f.init_model,
      balanced_levels=f.balanced_levels,
  )
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  app.run(main)
