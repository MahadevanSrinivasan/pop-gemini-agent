# Distilled Local Goal Classifier Plan

> **Status: Backlog / Post-Publish**
> Current priority: finish Level 2 clear with `gemini-decision-1` (`9743cfba`) → publish the X thread and blog post → then decide whether to implement and benchmark this distillation experiment.

---

## 1. Goal & Non-Negotiable Constraints

- **Objective:** Train a tiny (`<50 KB`), fast (`<1 ms p50`) local candidate-goal classifier distilled from `gemini-decision-1` decision traces to match or beat teacher accuracy on known *Prince of Persia* mechanics—capable of running natively on the `512 MB` Raspberry Pi 1 offline with zero cloud API calls.
- **Latency & Reliability Target:** Cut per-decision latency from `325–800 ms` (`p50`) / `5–21 s` (`p95`) down to `<1 ms p50` / `<2 ms p95` and eliminate `0.51/0.49` cloud border flips.
- **Zero Cheating / Zero Lookahead:** All input features must come strictly from the blank-slate `SimpleFogMap` and the current room's `/state` observation (`simple_agent.py`), never from unseen rooms or hardcoded level routes.

---

## 2. Problem Formulation (Candidate-Goal Scorer)

Frame goal selection as **pointwise / listwise scoring** `f(state, candidate_goal) -> logit`, picking `argmax` strictly over whichever `2–5` legal goals `available_goals(state, fog)` currently exposes in the room.

### Candidate Feature Vector (~18–23 numeric/boolean features per `(state, goal)` pair)

| Group | Features |
| :--- | :--- |
| **Goal Type (One-Hot)** | `GO_LEFT`, `GO_RIGHT`, `GO_UP`, `GO_DOWN`, `PRESS_BUTTON`, `PICKUP_SWORD`, `DRINK_POTION`, `FIGHT_GUARD`, `ENTER_EXIT_DOOR`, `FLEE_GUARD` |
| **Fog-of-War Graph** | `matches_bfs_target_dir`, `dst_is_unvisited`, `dst_visit_count` (clipped/log), `is_uturn_to_entered_from`, `room_turns_elapsed`, `goal_recent_fail_count` |
| **Room & Landmarks** | `have_sword`, `closed_gate_in_room`, `open_timed_gate_in_dir`, `unpressed_button_in_room`, `guard_alive_in_room`, `hp_ratio` (`hitp_curr / hitp_max`), `is_big_life_potion` (`H` vs. `+`) |

---

## 3. Teacher → Student Training Pipeline (Zero Manual Labeling)

1. **Trace Logging (Future Hook):** Add an optional `--trace_out=traces.jsonl` flag in `simple_agent.py` to record `(features_per_legal_goal, teacher_choice, teacher_probabilities, outcome_cleared)` on every `gemini-decision-1` decision across Level 1–2 runs (`~300–500` decision points).
2. **Candidate Student Models:**
   - **L2-Regularized Logistic Regression / Linear Pairwise Ranker:** `softmax` over legal goals using a pure-Python dot product at inference time (zero runtime dependencies; runs directly on Raspberry Pi 1 Python 3.7 stdlib).
   - **Shallow GBDT / Tiny 2-Layer MLP:** `LightGBM` / `scikit-learn` `HistGradientBoostingClassifier`, or an `~20 -> 32 -> 1` MLP exported to pure Python.
3. **Distillation Loss & DAgger:** Train with cross-entropy / KL-divergence against `gemini-decision-1`'s calibrated `ans.probabilities`, and optionally run DAgger (Dataset Aggregation) on any divergent failure states to close distribution shift.

---

## 4. Evaluation & Success Criteria (When Implemented)

- **Offline Split Accuracy:** `>= 95%` top-1 agreement with `gemini-decision-1` on held-out Level 2 decision traces (trained on Level 1 + partial Level 2, evaluated on held-out runs/level).
- **Live Pi Benchmark (Same Zero-Cheat Rules as `simple_agent.py`):**
  - `3-of-3` consecutive Level 1 clears (`0` deaths, tested on both cold start and warm restart).
  - Autonomous Level 2 clear (`level 2 -> 3`).
  - `<1 ms` `p50` / `<2 ms` `p95` decision latency and `0` cloud API calls.

---

## 5. Known Trade-off & Fallback Strategy

- **Where Local Student Excels:** Known dungeon mechanics (exploration, switches, timed gates, potions, sword pickup, guard combat, exit doors) with deterministic behavior and `~500x` lower latency.
- **Where `gemini-decision-1` Stays Necessary:** Zero-shot generalization on brand-new mechanics in later levels (e.g., Level 3 immortal skeleton, Level 4 mirror, Level 6 shadow). Keep `gemini-decision-1` available as a zero-shot teacher/fallback whenever encountering unseen mechanics.
