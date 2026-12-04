"""Deterministic tests for distillation features, local student, trainer, and System 0."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from pop_agent.agy_sdk_strategist import AgySdkStrategist
from pop_agent.distill_features import CANDIDATE_FEATURE_NAMES
from pop_agent.distill_features import GOAL_TYPES
from pop_agent.distill_features import GRID_CHANNELS
from pop_agent.distill_features import TraceLogger
from pop_agent.distill_features import extract_candidate_features
from pop_agent.distill_features import extract_grid_tensor
from pop_agent.distill_features import mirror_trace_record
from pop_agent.hybrid_agent import run_hybrid_episode
from pop_agent.local_student import LocalStudentPolicy
from pop_agent.simple_agent import SimpleFogMap
from pop_agent.train_student import _backward_numpy
from pop_agent.train_student import _init_params
from pop_agent.train_student import _masked_softmax_and_loss
from pop_agent.train_student import check_inference_parity
from pop_agent.train_student import compute_sample_weight
from pop_agent.train_student import evaluate_agreement
from pop_agent.train_student import forward_numpy
from pop_agent.train_student import generate_offline_traces
from pop_agent.train_student import prepare_batch
from pop_agent.train_student import save_weights_json
from pop_agent.train_student import train_student_model


def _make_state(
    room: int = 1,
    col: int = 4,
    row: int = 1,
    level: int = 1,
    have_sword: int = 0,
    hitp_curr: int = 3,
    hitp_max: int = 3,
    grid: list[str] | None = None,
    links: dict[str, int] | None = None,
    gates: list[dict[str, Any]] | None = None,
    guard: dict[str, Any] | None = None,
    left_edge_col: str = "",
    right_edge_col: str = "",
) -> dict[str, Any]:
  """Builds a synthetic SDLPoP ``/state`` payload."""
  g = grid or ["WWWWWWWWWW", "..........", "WWWWWWWWWW"]
  return {
      "ok": True,
      "level": level,
      "drawn_room": room,
      "have_sword": have_sword,
      "hitp_curr": hitp_curr,
      "hitp_max": hitp_max,
      "kid": {
          "room": room,
          "col": col,
          "row": row,
          "x": 58 + col * 14,
          "y": 118,
          "dir": "R",
          "alive": True,
      },
      "guard": guard or {"room": 0, "col": 0, "row": 0, "hp": 0, "alive": False},
      "room_links": links or {"left": 0, "right": 0, "up": 0, "down": 0},
      "left_edge_col": left_edge_col,
      "right_edge_col": right_edge_col,
      "above_bottom_row": "",
      "below_top_row": "",
      "grid": g,
      "grid_overlay": g,
      "gates": gates or [],
  }


class _FakeResponse:
  def __init__(self, payload: str) -> None:
    self._payload = payload

  async def text(self) -> str:
    return self._payload


class _FakeAgent:
  def __init__(self, replies: list[str]) -> None:
    self._replies = list(replies)
    self.prompts: list[str] = []

  async def __aenter__(self) -> "_FakeAgent":
    return self

  async def __aexit__(self, *exc: Any) -> None:
    return None

  async def chat(self, prompt: str) -> _FakeResponse:
    self.prompts.append(prompt)
    return _FakeResponse(self._replies.pop(0) if self._replies else "{}")


class DistillStudentTest(parameterized.TestCase):
  """Unit and integration tests for Phase 1 + Phase 2 distillation."""

  def test_pi_stdlib_only_imports(self) -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src" / "pop_agent"
    forbidden = {"numpy", "torch", "sklearn", "absl", "google", "pop_agent.simple_agent"}
    for fname in ("distill_features.py", "local_student.py"):
      tree = ast.parse((src_dir / fname).read_text(encoding="utf-8"))
      imported: set[str] = set()
      for node in ast.walk(tree):
        if isinstance(node, ast.Import):
          imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
          imported.add(node.module)
      for mod in imported:
        top = mod.split(".")[0]
        self.assertNotIn(top, forbidden, f"{fname} imported {mod}")
        self.assertNotIn(mod, forbidden, f"{fname} imported {mod}")

  def test_extract_grid_tensor_channels_and_positions(self) -> None:
    self.assertLen(GRID_CHANNELS, 16)
    state = _make_state(
        room=5,
        col=2,
        row=1,
        grid=[
            "W_sLcGOW..",
            ".B.S.E.H+-",
            "WWWWWWWWWW",
        ],
        gates=[
            {"row": 0, "col": 5, "type": "gate", "is_open": True},
            {"row": 0, "col": 6, "type": "gate", "is_open": False},
        ],
        guard={"room": 5, "row": 1, "col": 7, "hp": 3, "alive": True},
    )
    tensor = extract_grid_tensor(state)
    self.assertLen(tensor, 16)
    for ch in tensor:
      self.assertLen(ch, 3)
      for row in ch:
        self.assertLen(row, 10)

    idx = {name: i for i, name in enumerate(GRID_CHANNELS)}
    self.assertEqual(tensor[idx["W"]][0][0], 1.0)
    self.assertEqual(tensor[idx["_"]][0][1], 1.0)
    self.assertEqual(tensor[idx["s"]][0][2], 1.0)
    self.assertEqual(tensor[idx["L"]][0][3], 1.0)
    self.assertEqual(tensor[idx["c"]][0][4], 1.0)
    # Gate overrides: (0,5) is open -> G_open; (0,6) is closed -> G_closed.
    self.assertEqual(tensor[idx["G_open"]][0][5], 1.0)
    self.assertEqual(tensor[idx["G_closed"]][0][5], 0.0)
    self.assertEqual(tensor[idx["G_closed"]][0][6], 1.0)
    self.assertEqual(tensor[idx["G_open"]][0][6], 0.0)
    self.assertEqual(tensor[idx["B"]][1][1], 1.0)
    self.assertEqual(tensor[idx["S"]][1][3], 1.0)
    self.assertEqual(tensor[idx["E"]][1][5], 1.0)
    self.assertEqual(tensor[idx["H"]][1][7], 1.0)
    self.assertEqual(tensor[idx["+"]][1][8], 1.0)
    self.assertEqual(tensor[idx["-"]][1][9], 1.0)
    self.assertEqual(tensor[idx["K"]][1][2], 1.0)
    self.assertEqual(tensor[idx["G_live"]][1][7], 1.0)

  def test_extract_candidate_features_and_mirror_equivariance(self) -> None:
    self.assertLen(GOAL_TYPES, 10)
    self.assertLen(CANDIDATE_FEATURE_NAMES, 30)

    fog = SimpleFogMap()
    state = _make_state(
        room=1,
        col=3,
        row=1,
        have_sword=1,
        hitp_curr=2,
        hitp_max=4,
        grid=["WWWWWWWWWW", ".B..H+..E.", "WWWWWWWWWW"],
        links={"left": 2, "right": 3, "up": 0, "down": 0},
        gates=[
            {"row": 1, "col": 8, "type": "exit_door", "is_open": True},
            {"row": 0, "col": 9, "type": "gate", "is_open": False},
        ],
        guard={"room": 1, "row": 1, "col": 6, "hp": 3, "alive": True},
    )
    fog.observe(state)
    fog.rooms[2] = {
        "grid": ["WWWWWWWWWW", "..........", "WWWWWWWWWW"],
        "room_links": {"left": 0, "right": 1, "up": 0, "down": 0},
        "swords": [],
        "buttons": [],
        "exit_doors": [],
        "non_exit_gates": [],
        "guard_alive": False,
    }
    fog.visit_counts[2] = 3
    fog.record_transition(1, 1, "left", dst_rm=2, dst_row=1, ok=False, died=True, entry_hazard=True)
    fog.record_failed_goal(1, 1, "GO_LEFT")

    goals = {
        "GO_LEFT": "left to rm2",
        "GO_RIGHT": "right to rm3",
        "PRESS_BUTTON": "btn",
        "ENTER_EXIT_DOOR": "exit",
    }
    feats = extract_candidate_features(
        state=state,
        fog=fog,
        goals=goals,
        entered_from=2,
        room_turns=5,
        blocked_goals=("GO_LEFT",),
        recent_rooms=(4, 2, 1),
    )
    self.assertEqual(set(feats.keys()), set(goals.keys()))
    f_idx = {n: i for i, n in enumerate(CANDIDATE_FEATURE_NAMES)}
    left_vec = feats["GO_LEFT"]
    right_vec = feats["GO_RIGHT"]
    self.assertLen(left_vec, 30)
    self.assertEqual(left_vec[f_idx["dst_is_known_dead_end"]], 1.0)
    self.assertEqual(left_vec[f_idx["dst_leads_to_unvisited_frontier"]], 0.0)
    self.assertEqual(left_vec[f_idx["dst_leads_to_landmark"]], 0.0)
    self.assertEqual(left_vec[f_idx["edge_fail_or_death_rate"]], 1.0)
    self.assertEqual(left_vec[f_idx["in_n_room_cycle"]], 1.0)
    self.assertEqual(left_vec[f_idx["dst_entry_hazard"]], 1.0)
    self.assertEqual(right_vec[f_idx["dst_is_known_dead_end"]], 0.0)
    self.assertEqual(right_vec[f_idx["dst_leads_to_unvisited_frontier"]], 1.0)
    self.assertEqual(right_vec[f_idx["in_n_room_cycle"]], 0.0)
    self.assertEqual(left_vec[f_idx["goal_GO_LEFT"]], 1.0)
    self.assertEqual(left_vec[f_idx["goal_GO_RIGHT"]], 0.0)
    self.assertEqual(left_vec[f_idx["is_uturn"]], 1.0)
    self.assertEqual(left_vec[f_idx["dst_is_unvisited"]], 0.0)
    self.assertGreater(left_vec[f_idx["dst_visit_count_log"]], 0.0)
    self.assertEqual(left_vec[f_idx["goal_is_blocked"]], 1.0)
    self.assertEqual(right_vec[f_idx["dst_is_unvisited"]], 1.0)
    self.assertEqual(right_vec[f_idx["is_uturn"]], 0.0)
    self.assertEqual(right_vec[f_idx["have_sword"]], 1.0)
    self.assertEqual(right_vec[f_idx["closed_gate_in_room"]], 1.0)
    self.assertEqual(right_vec[f_idx["unpressed_button_in_room"]], 1.0)
    self.assertEqual(right_vec[f_idx["guard_alive_in_room"]], 1.0)
    self.assertAlmostEqual(right_vec[f_idx["hp_ratio"]], 0.5)
    self.assertEqual(right_vec[f_idx["has_big_life_potion"]], 1.0)
    self.assertEqual(right_vec[f_idx["has_small_red_potion"]], 1.0)
    self.assertEqual(right_vec[f_idx["has_exit_door_open"]], 1.0)
    self.assertAlmostEqual(right_vec[f_idx["room_turns_norm"]], 0.5)

    record = {
        "level": 1,
        "room": 1,
        "grid_tensor": extract_grid_tensor(state),
        "candidate_features": feats,
        "teacher_choice": "GO_RIGHT",
        "teacher_probs": {"GO_RIGHT": 0.7, "GO_LEFT": 0.1, "PRESS_BUTTON": 0.1, "ENTER_EXIT_DOOR": 0.1},
        "source": "S1",
        "s2_override": False,
        "cleared": True,
    }
    mirrored = mirror_trace_record(record)
    self.assertEqual(mirrored["teacher_choice"], "GO_LEFT")
    self.assertAlmostEqual(mirrored["teacher_probs"]["GO_LEFT"], 0.7)
    self.assertAlmostEqual(mirrored["teacher_probs"]["GO_RIGHT"], 0.1)
    # Mirrored grid column 0..9 equals reversed original row.
    idx_k = GRID_CHANNELS.index("K")
    self.assertEqual(mirrored["grid_tensor"][idx_k][1][9 - 3], 1.0)
    # Mirrored GO_LEFT carries original GO_RIGHT's unvisited/uturn attrs + GO_LEFT one-hot.
    m_left = mirrored["candidate_features"]["GO_LEFT"]
    self.assertEqual(m_left[f_idx["goal_GO_LEFT"]], 1.0)
    self.assertEqual(m_left[f_idx["goal_GO_RIGHT"]], 0.0)
    self.assertEqual(m_left[f_idx["dst_is_unvisited"]], 1.0)
    self.assertEqual(m_left[f_idx["is_uturn"]], 0.0)

  def test_trace_logger_immediate_and_buffered_jsonl(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      path = Path(td) / "traces.jsonl"
      logger = TraceLogger(path)
      grid = extract_grid_tensor(_make_state())
      feats = {"GO_LEFT": [0.0] * 30, "GO_RIGHT": [0.0] * 30}
      logger.log(
          level=1,
          room=1,
          grid_tensor=grid,
          candidate_features=feats,
          teacher_choice="GO_RIGHT",
          teacher_probs={"GO_RIGHT": 0.9, "GO_LEFT": 0.1},
          source="S1",
          s2_override=False,
          cleared=True,
      )
      logger.buffer_step(
          level=2,
          room=4,
          grid_tensor=grid,
          candidate_features=feats,
          teacher_choice="GO_LEFT",
          teacher_probs={"GO_LEFT": 0.95, "GO_RIGHT": 0.05},
          source="S2",
          s2_override=True,
      )
      flushed = logger.flush_episode(cleared=False)
      self.assertEqual(flushed, 1)
      lines = path.read_text(encoding="utf-8").strip().splitlines()
      self.assertLen(lines, 2)
      r0, r1 = json.loads(lines[0]), json.loads(lines[1])
      self.assertTrue(r0["cleared"])
      self.assertEqual(r1["source"], "S2")
      self.assertTrue(r1["s2_override"])
      self.assertFalse(r1["cleared"])

  def test_sample_weights_and_tile_cnn_gradients(self) -> None:
    self.assertAlmostEqual(
        compute_sample_weight({"s2_override": True, "cleared": True}), 3.0
    )
    self.assertAlmostEqual(
        compute_sample_weight({"s2_override": False, "cleared": False}), 0.5
    )

    train_recs, _ = generate_offline_traces()
    batch = prepare_batch(train_recs[:6])
    rng = np.random.default_rng(7)
    params = _init_params("tile_cnn", rng)
    logits, cache = forward_numpy("tile_cnn", params, batch.grids, batch.cand_feats)
    loss0, d_logits, _ = _masked_softmax_and_loss(
        logits, batch.target_probs, batch.mask, batch.sample_weights
    )
    grads = _backward_numpy("tile_cnn", params, cache, d_logits)

    eps = 1e-6
    for key in ("conv1_w", "conv2_w", "mlp_w1", "mlp_w2"):
      flat_p = params[key].ravel()
      flat_g = grads[key].ravel()
      for idx in (0, len(flat_p) // 2, len(flat_p) - 1):
        orig = flat_p[idx]
        flat_p[idx] = orig + eps
        l_p, _ = forward_numpy("tile_cnn", params, batch.grids, batch.cand_feats)
        loss_p, _, _ = _masked_softmax_and_loss(
            l_p, batch.target_probs, batch.mask, batch.sample_weights
        )
        flat_p[idx] = orig - eps
        l_m, _ = forward_numpy("tile_cnn", params, batch.grids, batch.cand_feats)
        loss_m, _, _ = _masked_softmax_and_loss(
            l_m, batch.target_probs, batch.mask, batch.sample_weights
        )
        flat_p[idx] = orig
        fd = (loss_p - loss_m) / (2.0 * eps)
        self.assertAlmostEqual(
            float(flat_g[idx]), float(fd), delta=1e-5, msg=f"grad mismatch {key}[{idx}]"
        )
    self.assertGreater(loss0, 0.0)

  @parameterized.named_parameters(
      dict(testcase_name="linear", arch="linear", max_kb=2.0),
      dict(testcase_name="mlp", arch="mlp", max_kb=10.0),
      dict(testcase_name="tile_cnn", arch="tile_cnn", max_kb=20.0),
  )
  def test_trainer_export_and_pure_python_parity(
      self, arch: str, max_kb: float
  ) -> None:
    train_recs, val_recs = generate_offline_traces()
    params, exported = train_student_model(
        arch=arch, train_records=train_recs, epochs=180, lr=0.01, seed=11
    )
    with tempfile.TemporaryDirectory() as td:
      weights_path = Path(td) / f"student_{arch}.json"
      size_bytes = save_weights_json(exported, weights_path)
      self.assertLess(size_bytes / 1024.0, max_kb)
      student = LocalStudentPolicy.from_file(weights_path)

      max_diff = check_inference_parity(arch, params, student, val_recs)
      self.assertLess(max_diff, 1e-4)
      val_acc = evaluate_agreement(arch, params, val_recs)
      self.assertGreaterEqual(val_acc, 90.0)

      # Single-goal margin must equal 1.0.
      single_dec = student.decide_from_extracted(
          val_recs[0]["grid_tensor"], {"GO_LEFT": [0.0] * 30}
      )
      self.assertEqual(single_dec.goal, "GO_LEFT")
      self.assertEqual(single_dec.margin, 1.0)
      self.assertEqual(single_dec.confidence, 1.0)

      # Legacy 24-dim trace padding works seamlessly in prepare_batch.
      legacy_rec = {
          "grid_tensor": val_recs[0]["grid_tensor"],
          "candidate_features": {"GO_LEFT": [1.0] + [0.0] * 23, "GO_RIGHT": [0.0] * 24},
          "teacher_choice": "GO_LEFT",
          "teacher_probs": {"GO_LEFT": 0.9, "GO_RIGHT": 0.1},
      }
      padded_batch = prepare_batch([legacy_rec])
      self.assertEqual(padded_batch.cand_feats.shape, (1, 2, 30))

  def test_hybrid_agent_system0_fast_path_escalation_and_trace_out(self) -> None:
    # Train a quick linear student that prefers ENTER_EXIT_DOOR and GO_RIGHT.
    w = [0.0] * 24
    w[GOAL_TYPES.index("GO_RIGHT")] = 3.0
    w[GOAL_TYPES.index("ENTER_EXIT_DOOR")] = 4.0
    w[GOAL_TYPES.index("GO_LEFT")] = -1.0
    student_high = LocalStudentPolicy(
        {"arch": "linear", "feature_dim": 24, "w": w, "b": 0.0}
    )

    s1_rm1 = _make_state(
        room=1, col=5, row=1, level=1, have_sword=1, links={"left": 4, "right": 2}
    )
    s2_rm2 = _make_state(
        room=2,
        col=2,
        row=1,
        level=1,
        have_sword=1,
        links={"left": 1, "right": 3},
        gates=[{"row": 1, "col": 6, "type": "exit_door", "is_open": True}],
        grid=["WWWWWWWWWW", "......E...", "WWWWWWWWWW"],
    )
    s2_clear = _make_state(room=2, col=6, row=1, level=2, have_sword=1)

    # Case 1: High margin System 0 handles every turn locally (0 S1/S2 API calls, no client!).
    bridge_s0 = mock.MagicMock()
    bridge_s0.get_state.side_effect = [s1_rm1, s2_rm2, s2_rm2, s2_clear]
    bridge_s0.send_skill.return_value = {
        "status": "ok",
        "reason": "moved",
        "room_changed": True,
    }
    fake_agent_unused = _FakeAgent([])
    with (
        tempfile.TemporaryDirectory() as td,
        mock.patch("pop_agent.hybrid_agent.time.sleep"),
        mock.patch("pop_agent.simple_agent.time.sleep"),
    ):
      w_path = Path(td) / "student.json"
      save_weights_json(student_high._weights, w_path)
      telemetry_file = Path(td) / "stream_state.json"
      summary = run_hybrid_episode(
          bridge=bridge_s0,
          client=None,  # Verify zero API client required when S0 handles all turns.
          max_steps=10,
          student_weights=w_path,
          student_margin=0.25,
          telemetry_out=telemetry_file,
          strategist_factory=lambda: AgySdkStrategist(
              api_key="test-key", agent_factory=lambda _: fake_agent_unused
          ),
      )
      telemetry = json.loads(telemetry_file.read_text(encoding="utf-8"))

    self.assertTrue(summary["cleared"])
    self.assertEqual(summary["s0_calls"], 2)
    self.assertEqual(summary["s1_calls"], 0)
    self.assertEqual(summary["s2_calls"], 0)
    self.assertEqual(summary["local_autonomy_pct"], 100.0)
    self.assertEqual(telemetry["controller"], "S0")
    self.assertEqual(telemetry["s0_calls"], 2)
    self.assertEqual(telemetry["local_autonomy_pct"], 100.0)

    # Case 2: Low margin (0.0 weights -> margin=0 < 0.25) escalates to S1 + S2 and logs trace_out.
    student_uncertain = LocalStudentPolicy(
        {"arch": "linear", "feature_dim": 24, "w": [0.0] * 24, "b": 0.0}
    )
    bridge_esc = mock.MagicMock()
    bridge_esc.get_state.side_effect = [s1_rm1, s2_rm2, s2_rm2, s2_clear]
    bridge_esc.send_skill.return_value = {
        "status": "ok",
        "reason": "moved",
        "room_changed": True,
    }

    def _esc_s1(**kwargs: Any) -> SimpleNamespace:
      prompt = str(kwargs["input"])
      if "room=1 " in prompt:
        return SimpleNamespace(
            answers={
                "goal": SimpleNamespace(
                    choice="GO_LEFT",
                    confidence=0.52,
                    probabilities={"GO_LEFT": 0.52, "GO_RIGHT": 0.48},
                )
            }
        )
      return SimpleNamespace(
          answers={
              "goal": SimpleNamespace(
                  choice="ENTER_EXIT_DOOR",
                  confidence=0.95,
                  probabilities={"ENTER_EXIT_DOOR": 0.95, "GO_RIGHT": 0.05},
              )
          }
      )

    s1_client = mock.MagicMock()
    s1_client.decisions.create.side_effect = _esc_s1
    fake_agent_esc = _FakeAgent([
        '{"goal": "GO_RIGHT", "reasoning": "Go right to rm2"}',
        '{"goal": "ENTER_EXIT_DOOR", "reasoning": "Clear level"}',
    ])

    with (
        tempfile.TemporaryDirectory() as td,
        mock.patch("pop_agent.hybrid_agent.time.sleep"),
        mock.patch("pop_agent.simple_agent.time.sleep"),
    ):
      trace_file = Path(td) / "traces.jsonl"
      summary_esc = run_hybrid_episode(
          bridge=bridge_esc,
          client=s1_client,
          max_steps=10,
          student_policy=student_uncertain,
          student_margin=0.25,
          trace_out=trace_file,
          strategist_factory=lambda: AgySdkStrategist(
              api_key="test-key", agent_factory=lambda _: fake_agent_esc
          ),
      )
      trace_lines = trace_file.read_text(encoding="utf-8").strip().splitlines()

    self.assertTrue(summary_esc["cleared"])
    self.assertEqual(summary_esc["s0_calls"], 0)
    self.assertEqual(summary_esc["s1_calls"], 2)
    self.assertGreaterEqual(summary_esc["s2_calls"], 1)
    self.assertEqual(summary_esc["local_autonomy_pct"], 0.0)
    self.assertLen(trace_lines, 2)
    t0 = json.loads(trace_lines[0])
    self.assertEqual(t0["source"], "S2")
    self.assertTrue(t0["s2_override"])
    self.assertEqual(t0["teacher_choice"], "GO_RIGHT")
    self.assertTrue(t0["cleared"])

  def test_hybrid_agent_system0_bypasses_to_s2_on_stall(self) -> None:
    w = [0.0] * 24
    w[GOAL_TYPES.index("GO_LEFT")] = 4.0
    w[GOAL_TYPES.index("GO_RIGHT")] = -1.0
    student_stubborn = LocalStudentPolicy(
        {"arch": "linear", "feature_dim": 24, "w": w, "b": 0.0}
    )
    s1_stall = _make_state(
        room=1, col=5, row=1, level=1, have_sword=1, links={"left": 2, "right": 3}
    )
    s3_clear = _make_state(room=3, col=6, row=1, level=2, have_sword=1)

    bridge = mock.MagicMock()
    bridge.get_state.side_effect = [s1_stall] * 12 + [s3_clear]
    bridge.send_skill.side_effect = [
        {"status": "failed:blocked", "reason": "blocked", "room_changed": False}
    ] * 10 + [{"status": "ok", "reason": "moved", "room_changed": True}]

    def _s1_stubborn(**kwargs: Any) -> SimpleNamespace:
      criteria = kwargs["questions"]["goal"]["criteria"]
      ch = "GO_LEFT" if "GO_LEFT" in criteria else next(iter(criteria))
      return SimpleNamespace(
          answers={
              "goal": SimpleNamespace(
                  choice=ch, confidence=0.92, probabilities={ch: 0.92}
              )
          }
      )

    s1_client = mock.MagicMock()
    s1_client.decisions.create.side_effect = _s1_stubborn
    fake_agent = _FakeAgent([
        '{"goal": "GO_RIGHT", "reasoning": "Break stall via GO_RIGHT"}',
        '{"lesson": "Exit rm1 via GO_RIGHT when left is blocked."}',
    ])

    with (
        mock.patch("pop_agent.hybrid_agent.time.sleep"),
        mock.patch("pop_agent.simple_agent.time.sleep"),
    ):
      summary = run_hybrid_episode(
          bridge=bridge,
          client=s1_client,
          max_steps=15,
          student_policy=student_stubborn,
          student_margin=0.25,
          strategist_factory=lambda: AgySdkStrategist(
              api_key="test-key", agent_factory=lambda _: fake_agent
          ),
      )

    self.assertTrue(summary["cleared"])
    self.assertGreaterEqual(summary["s0_calls"], 1)
    self.assertGreaterEqual(summary["s1_calls"], 1)
    self.assertGreaterEqual(summary["s2_triggers"]["loop_or_stall"], 1)


if __name__ == "__main__":
  absltest.main()
