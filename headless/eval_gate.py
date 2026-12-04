"""Prove-before-promote headless evaluation gate for ActorCriticPolicy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
import json
import random
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging

from headless.headless_bridge import HeadlessPiBridge
from headless.headless_env import HeadlessSDLPoPEnv
from headless.ppo_policy import ActorCriticPolicy
from headless.ppo_policy import load_policy
from pop_agent import simple_agent


@dataclass(frozen=True)
class GateResult:
  """Structured outcome of a multi-level blank-slate policy evaluation."""

  passed: bool
  per_level: dict[int, dict[str, float]]
  overall_clear_rate: float
  avg_deaths: float
  avg_steps: float
  elapsed_s: float
  reason: str


def _evaluate_gate_outcome(
    per_level: dict[int, dict[str, float]],
    overall_clear_rate: float,
    avg_deaths: float,
    *,
    min_level_clear_rate: float,
    baseline: GateResult | None,
) -> tuple[bool, str]:
  """Checks per-level thresholds and optional non-regression baseline."""
  failing = [
      lvl
      for lvl, stats in sorted(per_level.items())
      if stats["clear_rate"] < min_level_clear_rate - 1e-9
  ]
  if failing:
    details = ", ".join(
        f"L{lvl}={per_level[lvl]['clear_rate']:.2f}" for lvl in failing
    )
    return (
        False,
        f"level clear_rate below {min_level_clear_rate:.2f}: {details}",
    )

  if baseline is not None:
    if overall_clear_rate < baseline.overall_clear_rate - 1e-9:
      return (
          False,
          f"clear_rate regressed ({overall_clear_rate:.3f} < "
          f"baseline {baseline.overall_clear_rate:.3f})",
      )
    if avg_deaths > baseline.avg_deaths + 0.5:
      return (
          False,
          f"avg_deaths regressed ({avg_deaths:.2f} > "
          f"baseline {baseline.avg_deaths:.2f} + 0.50)",
      )
    return True, "passed all levels and matched/exceeded baseline"

  return True, "passed all levels"


def evaluate_policy_gate(
    policy: ActorCriticPolicy,
    levels: Sequence[int],
    *,
    episodes_per_level: int = 3,
    max_steps: int = 200,
    temperature: float = 0.2,
    seed: int = 42,
    min_level_clear_rate: float = 0.66,
    baseline: GateResult | None = None,
    bridge: HeadlessPiBridge | None = None,
) -> GateResult:
  """Evaluates ``policy`` on blank-slate fixed-seed episodes across ``levels``.

  Args:
    policy: Pure-Python ``ActorCriticPolicy`` to evaluate.
    levels: Sequence of SDLPoP level numbers (1..14).
    episodes_per_level: Fixed-seed blank-slate episodes per level.
    max_steps: Maximum motor steps per evaluation episode.
    temperature: Sampling temperature passed to ``simple_agent.run_episode``.
    seed: Base RNG seed for deterministic per-episode sampling.
    min_level_clear_rate: Minimum required clear rate on every level.
    baseline: Optional champion ``GateResult`` for non-regression gating.
    bridge: Optional existing ``HeadlessPiBridge`` to reuse without double-init.

  Returns:
    A ``GateResult`` summarizing per-level and aggregate metrics and pass/fail.
  """
  t0 = time.monotonic()
  level_list = [int(lvl) for lvl in levels]
  if not level_list or episodes_per_level <= 0:
    return GateResult(
        passed=False,
        per_level={},
        overall_clear_rate=0.0,
        avg_deaths=0.0,
        avg_steps=0.0,
        elapsed_s=round(time.monotonic() - t0, 4),
        reason="empty levels or non-positive episodes_per_level",
    )

  owns_bridge = bridge is None
  if owns_bridge:
    env = HeadlessSDLPoPEnv(render_enabled=False)
    bridge = HeadlessPiBridge(
        env=env,
        start_level=level_list[0],
        auto_advance_level=True,
    )
  assert bridge is not None
  per_level: dict[int, dict[str, float]] = {}
  total_clears = 0
  total_deaths = 0
  total_steps = 0
  total_runs = 0

  orig_sleep = time.sleep
  time.sleep = bridge.advance_seconds  # type: ignore[assignment]
  try:
    for lvl in level_list:
      clears = 0
      deaths_sum = 0
      steps_sum = 0
      rooms_sum = 0
      for ep_idx in range(episodes_per_level):
        ep_rng = random.Random(int(seed) + lvl * 1009 + ep_idx)
        bridge.reset(lvl)
        policy.reset_memory()
        summary = simple_agent.run_episode(
            bridge,
            client=None,
            max_steps=max_steps,
            memory_path="",
            use_quicksave=False,
            student_policy=policy,
            student_margin=0.0,
            student_temperature=temperature,
            student_rng=ep_rng,
            adaptive_temp=True,
        )
        clears += int(bool(summary.get("cleared")))
        deaths_sum += int(summary.get("deaths", 0) or 0)
        steps_sum += int(summary.get("motor_steps", 0) or 0)
        rooms_sum += len(summary.get("visited_rooms", ()))

      denom = float(episodes_per_level)
      per_level[lvl] = {
          "clears": float(clears),
          "runs": denom,
          "clear_rate": clears / denom,
          "avg_deaths": deaths_sum / denom,
          "avg_steps": steps_sum / denom,
          "avg_rooms": rooms_sum / denom,
      }
      total_clears += clears
      total_deaths += deaths_sum
      total_steps += steps_sum
      total_runs += episodes_per_level
  finally:
    time.sleep = orig_sleep  # type: ignore[assignment]
    if owns_bridge:
      bridge.close()

  overall_clear_rate = total_clears / float(total_runs)
  avg_deaths = total_deaths / float(total_runs)
  avg_steps = total_steps / float(total_runs)
  passed, reason = _evaluate_gate_outcome(
      per_level,
      overall_clear_rate,
      avg_deaths,
      min_level_clear_rate=min_level_clear_rate,
      baseline=baseline,
  )
  return GateResult(
      passed=passed,
      per_level=per_level,
      overall_clear_rate=overall_clear_rate,
      avg_deaths=avg_deaths,
      avg_steps=avg_steps,
      elapsed_s=round(time.monotonic() - t0, 3),
      reason=reason,
  )


def main(argv: Sequence[str]) -> None:
  """Abseil CLI entrypoint for running the headless evaluation gate."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected arguments: {argv[1:]}")
  f = flags.FLAGS
  levels = [int(x.strip()) for x in f.levels.split(",") if x.strip()]
  policy = load_policy(f.model_path)
  result = evaluate_policy_gate(
      policy,
      levels,
      episodes_per_level=f.episodes_per_level,
      max_steps=f.max_steps,
      temperature=f.temperature,
      seed=f.seed,
      min_level_clear_rate=f.min_level_clear_rate,
  )
  logging.info(
      "Eval gate passed=%s clear_rate=%.3f avg_deaths=%.2f avg_steps=%.1f "
      "elapsed=%.2fs (%s)",
      result.passed,
      result.overall_clear_rate,
      result.avg_deaths,
      result.avg_steps,
      result.elapsed_s,
      result.reason,
  )
  print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
  flags.DEFINE_string("model_path", "models/pop_ppo_l1234.json", "Path to ActorCriticPolicy JSON weights.")
  flags.DEFINE_string("levels", "1,2,3,4", "Comma-separated SDLPoP levels to evaluate.")
  flags.DEFINE_integer("episodes_per_level", 3, "Blank-slate fixed-seed episodes per level.", lower_bound=1)
  flags.DEFINE_integer("max_steps", 200, "Max motor steps per evaluation episode.", lower_bound=10)
  flags.DEFINE_float("temperature", 0.2, "Policy sampling temperature during evaluation.")
  flags.DEFINE_integer("seed", 42, "Base random seed.")
  flags.DEFINE_float("min_level_clear_rate", 0.66, "Minimum required clear rate per level.")
  app.run(main)
