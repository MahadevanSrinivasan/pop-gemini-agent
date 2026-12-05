"""CPU-friendly PyTorch Causal Transformer trainer (BC warm-start + PPO + Go-Explore)."""

from __future__ import annotations

from collections.abc import Sequence
import copy, gc, json, math, os, random, resource, tempfile, time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from absl import app, flags, logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from headless.eval_gate import GateResult, evaluate_policy_gate
from headless.headless_bridge import HeadlessPiBridge
from headless.ppo_rollout import ArchiveCell, TrainingBridgeProxy, build_bptt_segments, ppo_reward
from headless.transformer_policy import ARCH_NAME, CausalTransformerPolicy
from headless.transformer_rollout import TorchRolloutRecorder, collect_bc_episodes, evaluate_gate_subprocess, ppo_update_epoch, run_bc_warmstart
from pop_agent import simple_agent

FLAGS = flags.FLAGS
flags.DEFINE_string("levels", "1,2,3,4,5,6,7", "Comma-separated SDLPoP levels.")
flags.DEFINE_string("init_model", "", "Optional CausalTransformerPolicy JSON checkpoint to initialize from.")
flags.DEFINE_string("out_model", "models/pop_transformer_l1234567.json", "Output checkpoint JSON.")
flags.DEFINE_string("focus_levels", "", "Optional comma-separated levels to oversample in PPO batches.")
flags.DEFINE_string("teacher_models", "models/pop_ppo_l1234567_all7.json,models/pop_ppo_l1234567_champion.json,models/pop_ppo_l12345.json,models/pop_ppo_l1234.json", "Comma-separated GRU teacher JSON paths for multi-teacher BC warm-start.")
flags.DEFINE_integer("bc_epochs", 35, "Supervised BC warm-start epochs.", lower_bound=0)
flags.DEFINE_integer("bc_episodes_per_level", 6, "Cleared episodes per level for BC.", lower_bound=1)
flags.DEFINE_integer("iterations", 24, "Maximum PPO update iterations.", lower_bound=1)
flags.DEFINE_integer("episodes_per_batch", 14, "Rollout episodes per PPO batch.", lower_bound=1)
flags.DEFINE_integer("max_steps", 220, "Max motor steps per episode.", lower_bound=10)
flags.DEFINE_integer("ppo_epochs", 4, "PPO optimization epochs per batch.", lower_bound=1)
flags.DEFINE_float("lr", 2e-4, "AdamW learning rate.")
flags.DEFINE_float("kl_anchor_coef", 0.0, "Optional KL anchor coefficient to --init_model.")
flags.DEFINE_float("go_explore_prob", 0.25, "Probability of Go-Explore reset on uncleared levels.")
flags.DEFINE_integer("eval_every", 4, "Run eval_gate every N iterations.", lower_bound=1)
flags.DEFINE_integer("eval_episodes", 3, "Episodes per level in eval_gate.", lower_bound=1)
flags.DEFINE_float("eval_temp", 0.2, "Sampling temperature for eval_gate.")
flags.DEFINE_float("min_level_clear_rate", 0.66, "Target minimum clear rate per level.")
flags.DEFINE_float("max_wall_minutes", 25.0, "Wall-clock training budget in minutes.")
flags.DEFINE_bool("subprocess_eval", False, "Evaluate via fresh eval_gate.py subprocess for exact seed parity.")
flags.DEFINE_integer("seed", 42, "Random seed.")


class TransformerBlock(nn.Module):
  """Pre-LN Causal Self-Attention + GELU FFN block matching NumPy inference."""

  def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 128) -> None:
    """Initializes attention and feed-forward layers."""
    super().__init__()
    self.n_heads, self.head_dim = n_heads, d_model // n_heads
    self.ln1, self.qkv = nn.LayerNorm(d_model, eps=1e-5), nn.Linear(d_model, 3 * d_model)
    self.proj, self.ln2 = nn.Linear(d_model, d_model), nn.LayerNorm(d_model, eps=1e-5)
    self.ff1, self.ff2 = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model)

  def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Applies Pre-LN causal self-attention and MLP residual blocks."""
    b, t, d = h.shape
    qkv = self.qkv(self.ln1(h)).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    attn = torch.softmax(torch.matmul(qkv[0], qkv[1].transpose(-2, -1)) / math.sqrt(self.head_dim) + mask[:t, :t], dim=-1)
    h = h + self.proj(torch.matmul(attn, qkv[2]).transpose(1, 2).contiguous().view(b, t, d))
    return h + self.ff2(F.gelu(self.ff1(self.ln2(h)), approximate="tanh"))


class CausalTransformerNet(nn.Module):
  """PyTorch twin of ``CausalTransformerPolicy`` (94,210 parameters)."""

  def __init__(self, feature_dim: int = 30, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, d_ff: int = 128, max_context: int = 64) -> None:
    """Initializes encoder, causal transformer stack, and actor-critic heads."""
    super().__init__()
    self.feature_dim, self.d_model, self.n_heads, self.n_layers, self.d_ff, self.max_context = feature_dim, d_model, n_heads, n_layers, d_ff, max_context
    self.enc_lin, self.enc_ln = nn.Linear(feature_dim, d_model), nn.LayerNorm(d_model, eps=1e-5)
    self.turn_lin, self.turn_ln = nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model, eps=1e-5)
    self.pos_emb = nn.Parameter(torch.randn(max_context, d_model) * 0.02)
    self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
    self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
    self.act1, self.act2 = nn.Linear(2 * d_model, d_model), nn.Linear(d_model, 1)
    self.val1, self.val2 = nn.Linear(d_model, d_model), nn.Linear(d_model, 1)
    self.register_buffer("causal_mask", torch.triu(torch.full((max_context, max_context), -1e9), diagonal=1), persistent=False)
    s_d = math.sqrt(1.0 / d_model)
    inits = [(self.enc_lin, math.sqrt(2.0 / feature_dim)), (self.turn_lin, math.sqrt(0.5) * s_d), (self.act1, math.sqrt(0.5) * s_d), (self.act2, 0.05 * s_d), (self.val1, s_d), (self.val2, 0.05 * s_d)]
    for blk in self.blocks:
      inits.extend([(blk.qkv, s_d), (blk.proj, s_d), (blk.ff1, s_d), (blk.ff2, math.sqrt(2.0 / d_ff))])
    for m, std in inits:
      nn.init.normal_(m.weight, std=std)
      nn.init.zeros_(m.bias)

  def encode_turn(self, x_cand: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encodes candidate features into embeddings and a pooled turn token."""
    ce = F.gelu(self.enc_ln(self.enc_lin(x_cand)), approximate="tanh")
    return ce, F.gelu(self.turn_ln(self.turn_lin(torch.cat([ce.mean(0), ce.max(0).values], -1))), approximate="tanh")

  def attend_sequence(self, seq: torch.Tensor) -> torch.Tensor:
    """Runs positional embedding, causal Transformer blocks, and final LayerNorm."""
    h = seq + self.pos_emb[: seq.shape[1]].unsqueeze(0)
    for blk in self.blocks:
      h = blk(h, self.causal_mask)
    return self.ln_f(h)

  def _score(self, ce: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:
    return self.act2(F.gelu(self.act1(torch.cat([ce, c_t.unsqueeze(0).expand(ce.shape[0], -1)], -1)), approximate="tanh")).squeeze(-1)

  @torch.no_grad()
  def forward_step_single(self, x_cand: torch.Tensor, hist: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs single-step causal inference for rollout collection."""
    ce, tok = self.encode_turn(x_cand)
    c_t = self.attend_sequence(torch.stack((hist + [tok])[-self.max_context :], 0).unsqueeze(0))[0, -1]
    return self._score(ce, c_t), self.val2(F.gelu(self.val1(c_t), approximate="tanh")).squeeze(-1), tok

  def forward_episode_segment(
      self, step_x_list: list[torch.Tensor], hist_prefix: list[torch.Tensor] | None = None
  ) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Runs exact sliding-window causal forward pass over a segment of turns."""
    cand_embs, turn_toks = zip(*(self.encode_turn(x) for x in step_x_list))
    prefix = hist_prefix or []
    p_len, all_toks, c_steps = len(prefix), prefix + list(turn_toks), []
    first_end = min(len(all_toks), self.max_context)
    if p_len < first_end:
      out0 = self.attend_sequence(torch.stack(all_toks[:first_end], 0).unsqueeze(0))[0, p_len:]
      c_steps.extend(out0[i] for i in range(out0.shape[0]))
    start_full = max(p_len, self.max_context)
    if start_full < len(all_toks):
      wins = torch.stack([torch.stack(all_toks[i - self.max_context + 1 : i + 1], 0) for i in range(start_full, len(all_toks))], 0)
      out_rem = self.attend_sequence(wins)[:, -1, :]
      c_steps.extend(out_rem[i] for i in range(out_rem.shape[0]))
    return [self._score(ce, ct) for ce, ct in zip(cand_embs, c_steps)], self.val2(F.gelu(self.val1(torch.stack(c_steps, 0)), approximate="tanh")).squeeze(-1)


_BLK_KEYS = ("ln1", "qkv", "proj", "ln2", "ff1", "ff2")


def _top_param_pairs(net: CausalTransformerNet) -> list[tuple[torch.Tensor, str]]:
  return [
      (net.enc_lin.weight, "enc_w"), (net.enc_lin.bias, "enc_b"), (net.enc_ln.weight, "enc_ln_w"), (net.enc_ln.bias, "enc_ln_b"),
      (net.turn_lin.weight, "turn_w"), (net.turn_lin.bias, "turn_b"), (net.turn_ln.weight, "turn_ln_w"), (net.turn_ln.bias, "turn_ln_b"),
      (net.pos_emb, "pos_emb"), (net.ln_f.weight, "ln_f_w"), (net.ln_f.bias, "ln_f_b"),
      (net.act1.weight, "act1_w"), (net.act1.bias, "act1_b"), (net.act2.weight, "act2_w"), (net.act2.bias, "act2_b"),
      (net.val1.weight, "val1_w"), (net.val1.bias, "val1_b"), (net.val2.weight, "val2_w"), (net.val2.bias, "val2_b"),
  ]


def export_to_json_dict(net: CausalTransformerNet, decimals: int = 8) -> dict[str, Any]:
  """Exports ``CausalTransformerNet`` weights to a NumPy-compatible JSON dict."""
  arr = lambda t: np.round(t.detach().cpu().to(torch.float64).numpy(), decimals).tolist()
  out: dict[str, Any] = {
      "arch": ARCH_NAME, "feature_dim": net.feature_dim, "d_model": net.d_model, "n_heads": net.n_heads,
      "n_layers": net.n_layers, "d_ff": net.d_ff, "max_context": net.max_context, "param_count": sum(p.numel() for p in net.parameters()),
      "blocks": [{f"{k}_{s}": arr(getattr(getattr(b, k), "weight" if s == "w" else "bias")) for k in _BLK_KEYS for s in ("w", "b")} for b in net.blocks],
  }
  for p, k in _top_param_pairs(net):
    out[k] = round(float(p.detach().cpu().item()), decimals) if k in ("act2_b", "val2_b") else arr(p.view(-1) if k in ("act2_w", "val2_w") else p)
  return out


def save_transformer_json(net: CausalTransformerNet, path: str | Path, decimals: int = 8) -> Path:
  """Atomically writes ``CausalTransformerNet`` weights to ``path``."""
  out = Path(path)
  out.parent.mkdir(parents=True, exist_ok=True)
  tmp = out.with_suffix(".tmp")
  tmp.write_text(json.dumps(export_to_json_dict(net, decimals=decimals), separators=(",", ":")), encoding="utf-8")
  tmp.replace(out)
  return out


def load_transformer_json(path: str | Path) -> CausalTransformerNet:
  """Loads ``CausalTransformerNet`` weights from a NumPy-compatible JSON checkpoint."""
  data = json.loads(Path(path).read_text(encoding="utf-8"))
  if str(data.get("arch", "")).strip().lower() != ARCH_NAME:
    raise ValueError(f"Unsupported arch {data.get('arch')!r} in {path}, expected {ARCH_NAME!r}")
  net = CausalTransformerNet(int(data["feature_dim"]), int(data["d_model"]), int(data["n_heads"]), int(data["n_layers"]), int(data["d_ff"]), int(data["max_context"]))
  with torch.no_grad():
    for p, k in _top_param_pairs(net):
      p.copy_(torch.tensor(data[k], dtype=p.dtype).reshape_as(p))
    for blk, bd in zip(net.blocks, data["blocks"], strict=True):
      for k in _BLK_KEYS:
        for attr, s in (("weight", "w"), ("bias", "b")):
          t = getattr(getattr(blk, k), attr)
          t.copy_(torch.tensor(bd[f"{k}_{s}"], dtype=t.dtype).reshape_as(t))
  return net


def verify_numpy_parity(net: CausalTransformerNet, tol: float = 1e-5) -> tuple[float, float]:
  """Verifies PyTorch step & segment passes match pure-NumPy within ``tol``."""
  net.eval()
  np_pol = CausalTransformerPolicy.from_dict(export_to_json_dict(net))
  np_pol.reset_memory()
  rng, hist, xs, refs, step_diff = np.random.default_rng(123), [], [], [], 0.0
  for step in range(70):
    k = 2 + (step % 4)
    x_np = rng.normal(0.0, 1.0, size=(k, net.feature_dim)).astype(np.float32)
    np_l, np_v = np_pol.forward_step({f"G_{i}": x_np[i].tolist() for i in range(k)}, update_memory=True)
    x_t = torch.from_numpy(x_np)
    th_l, th_v, tok = net.forward_step_single(x_t, hist)
    hist = (hist + [tok])[-net.max_context :]
    xs.append(x_t)
    refs.append((th_l, th_v))
    step_diff = max(step_diff, float(np.max(np.abs(th_l.numpy() - np.array([np_l[f"G_{i}"] for i in range(k)])))), abs(float(th_v.item()) - np_v))
  ep_l, ep_v = net.forward_episode_segment(xs)
  seg_diff = max(max(float(torch.max(torch.abs(ep_l[i].detach() - rl))), abs(float(ep_v[i].item()) - float(rv.item()))) for i, (rl, rv) in enumerate(refs))
  if max(step_diff, seg_diff) >= tol:
    raise AssertionError(f"Parity failed: step={step_diff:.3e}, seg={seg_diff:.3e}")
  return step_diff, seg_diff


def train_transformer(levels: Sequence[int], out_path: Path, teacher_paths: Sequence[Path]) -> GateResult:
  """Trains ``CausalTransformerNet`` via multi-teacher BC + PPO-Clip + Go-Explore."""
  f = FLAGS
  torch.manual_seed(f.seed)
  rng = random.Random(f.seed)
  net = load_transformer_json(f.init_model) if f.init_model else CausalTransformerNet()
  ref_net = copy.deepcopy(net).eval() if (f.init_model and f.kl_anchor_coef > 0.0) else None
  if ref_net is not None:
    ref_net.requires_grad_(False)
  focus_levels = frozenset(int(x.strip()) for x in f.focus_levels.split(",") if x.strip())
  s_err, seg_err = verify_numpy_parity(net)
  logging.info("Parity OK (params=%d, init=%s, step_err=%.2e, seg_err=%.2e)", sum(p.numel() for p in net.parameters()), f.init_model or "random", s_err, seg_err)
  opt, bridge, archive = torch.optim.AdamW(net.parameters(), lr=f.lr, weight_decay=1e-4), HeadlessPiBridge(start_level=levels[0]), {}
  best_score, best_gate, t0 = None, None, time.monotonic()
  try:
    if f.bc_epochs > 0:
      bc_eps = collect_bc_episodes(bridge, teacher_paths, levels, per_level=f.bc_episodes_per_level, max_steps=f.max_steps, seed=f.seed)
      logging.info("Collected %d BC episodes across %d levels", len(bc_eps), len(levels))
      run_bc_warmstart(net, opt, bc_eps, levels, f.bc_epochs, rng)
      del bc_eps
      gc.collect()
    recent_clear = {l: 0.0 for l in levels}
    with bridge.accelerated_sleep(), tempfile.TemporaryDirectory() as td:
      fog_tmp = Path(td) / "go_explore_fog.json"
      for it in range(0, f.iterations + 1):
        if it > 0:
          if (time.monotonic() - t0) / 60.0 >= f.max_wall_minutes:
            break
          ent_c = 0.02 + (float(it - 1) / float(max(1, f.iterations - 1))) * (0.004 - 0.02)
          segments, clears, counts = [], {l: 0 for l in levels}, {l: 0 for l in levels}
          uncleared = [l for l in levels if recent_clear[l] < 1.0]
          focus_pool = [l for l in uncleared for _ in range(3 if l in focus_levels else 1)] or list(focus_levels)
          net.eval()
          for ep_i in range(f.episodes_per_batch):
            lvl = levels[ep_i] if ep_i < len(levels) else (focus_pool[(ep_i - len(levels)) % len(focus_pool)] if focus_pool else levels[ep_i % len(levels)])
            counts[lvl] += 1
            rec = TorchRolloutRecorder(net, rng, archive, bridge, lvl)
            mem_arg, ep_max = "", f.max_steps
            if recent_clear[lvl] < 0.99 and archive.get(lvl) and rng.random() < f.go_explore_prob:
              cells = list(archive[lvl].values())
              cell = rng.choices(cells, weights=[1.0 / math.sqrt(c.visits + 1.0) for c in cells], k=1)[0]
              cell.visits += 1
              bridge.reset(lvl)
              bridge.load_snapshot(cell.snap)
              rec.reset_memory(cell.h_t)  # type: ignore[arg-type]
              if cell.fog_dict:
                fog_tmp.write_text(json.dumps(cell.fog_dict), encoding="utf-8")
                mem_arg = str(fog_tmp)
              ep_max = min(f.max_steps, 110)
            if not mem_arg:
              bridge.reset(lvl)
              rec.reset_memory(None)
            traj: list[dict[str, Any]] = []
            summary = simple_agent.run_episode(TrainingBridgeProxy(bridge, rec), client=None, max_steps=ep_max, memory_path=mem_arg, use_quicksave=False, student_policy=rec, student_margin=0.0, student_temperature=(0.25 if ep_i < len(levels) else 0.7), student_rng=rng, rl_trajectory_out=traj, reward_fn=ppo_reward)
            clears[lvl] += int(bool(summary.get("cleared")))
            segs = build_bptt_segments(rec, traj, gamma=0.98, gae_lambda=0.95)
            for s_idx, sg in enumerate(segs):
              sg["hist_prefix"], sg["level"] = (rec.init_hist_tokens if s_idx == 0 else []), lvl
            segments.extend(segs)
          for l in levels:
            if counts[l] > 0:
              recent_clear[l] = 0.6 * recent_clear[l] + 0.4 * (clears[l] / counts[l])
          advs = np.array([st["advantage"] for sg in segments for st in sg["steps"]], dtype=np.float32)
          if advs.size > 1:
            m_a, s_a = float(advs.mean()), max(float(advs.std()), 1e-6)
            for sg in segments:
              for st in sg["steps"]:
                st["advantage"] = (st["advantage"] - m_a) / s_a
          for _ in range(f.ppo_epochs):
            if ppo_update_epoch(net, opt, segments, ent_coef=ent_c, clip_eps=0.15, vf_coef=0.5, grad_clip=0.5, rng=rng, ref_net=ref_net, kl_anchor_coef=f.kl_anchor_coef, focus_levels=focus_levels):
              break
        if it == 0 or it % f.eval_every == 0 or it == f.iterations:
          net.eval()
          if f.subprocess_eval:
            cand_tmp = Path(td) / "cand.json"
            save_transformer_json(net, cand_tmp)
            gate = evaluate_gate_subprocess(str(cand_tmp), levels, episodes_per_level=f.eval_episodes, max_steps=f.max_steps, temperature=f.eval_temp, seed=f.seed, min_level_clear_rate=f.min_level_clear_rate)
          else:
            gate = evaluate_policy_gate(CausalTransformerPolicy.from_dict(export_to_json_dict(net)), levels, episodes_per_level=f.eval_episodes, max_steps=f.max_steps, temperature=f.eval_temp, seed=f.seed, min_level_clear_rate=f.min_level_clear_rate, bridge=bridge)
          if it == 0:
            recent_clear = {l: gate.per_level[l]["clear_rate"] for l in levels}
          score = (int(gate.passed), sum(1 for v in gate.per_level.values() if v["clear_rate"] >= f.min_level_clear_rate - 1e-9), round(gate.overall_clear_rate, 4), -gate.avg_deaths, -gate.avg_steps)
          tag = ""
          if best_score is None or score > best_score:
            best_score, best_gate = score, gate
            save_transformer_json(net, out_path)
            tag = " [BEST]"
          logging.info("Iter %2d/%d | pass=%s | clr=%.3f | d=%.2f | %s | rss=%.1fMB%s", it, f.iterations, gate.passed, gate.overall_clear_rate, gate.avg_deaths, " ".join(f"L{l}={gate.per_level[l]['clear_rate']:.2f}" for l in levels), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, tag)
          if gate.passed and gate.overall_clear_rate >= 0.90:
            break
  finally:
    bridge.close()
  assert best_gate is not None
  return best_gate


def main(argv: Sequence[str]) -> None:
  """Abseil CLI entrypoint for local CPU-friendly Causal Transformer training."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected arguments: {argv[1:]}")
  torch.set_num_threads(1)
  gate = train_transformer([int(x.strip()) for x in FLAGS.levels.split(",") if x.strip()], Path(FLAGS.out_model), [Path(x.strip()) for x in FLAGS.teacher_models.split(",") if x.strip()])
  print(json.dumps({"out_model": FLAGS.out_model, "passed": gate.passed, "overall_clear_rate": gate.overall_clear_rate, "per_level": gate.per_level}, indent=2))


if __name__ == "__main__":
  app.run(main)
