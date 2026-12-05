"""Local 12 FPS SDLPoP PPO showcase and 1280x720 self-improving broadcast server.

Runs SDLPoP in-process via ``HeadlessSDLPoPEnv(render_enabled=True)`` and
``HeadlessPiBridge`` using ``ActorCriticPolicy`` (0 LLM API calls, blank-slate
fog-of-war, ``use_quicksave=False``), optionally performing online zero-LLM
PPO-Clip + GAE updates between episodes with a clear-conditioned speed bonus.
"""

from __future__ import annotations

from collections import Counter
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from datetime import timezone
from functools import lru_cache
from functools import partial
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import random
import signal
import threading
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from headless.eval_gate import GateResult
from headless.eval_gate import evaluate_policy_gate
from headless.headless_bridge import HeadlessPiBridge
from headless.headless_env import HeadlessSDLPoPEnv
from headless.ppo_policy import ActorCriticPolicy
from headless.ppo_policy import NumpyPolicyArrays
from headless.ppo_policy import episode_ppo_loss_and_grads
from headless.ppo_policy import load_policy
from headless.ppo_policy import policy_from_dict
from headless.ppo_rollout import AdamWOptimizer
from headless.ppo_rollout import RolloutRecorder
from headless.ppo_rollout import TrainingBridgeProxy as _TrainingBridgeProxy
from headless.ppo_rollout import build_bptt_segments as _build_bptt_segments
from headless.ppo_rollout import ppo_reward
from pop_agent import simple_agent

FLAGS = flags.FLAGS

flags.DEFINE_string("host", "0.0.0.0", "Host interface to bind HTTP server.")
flags.DEFINE_integer("port", 8089, "TCP port for the local live stream.")
flags.DEFINE_string(
    "model_path",
    "models/pop_ppo_l1234.json",
    "Path to base ActorCriticPolicy JSON weights.",
)
flags.DEFINE_string(
    "levels",
    "1,2,3,4",
    "Comma-separated levels to cycle continuously.",
)
flags.DEFINE_float("fps", 12.0, "Target simulation and stream FPS.")
flags.DEFINE_integer("max_steps", 260, "Max motor steps per level attempt.")
flags.DEFINE_integer("jpeg_quality", 85, "JPEG quality (1-95) for frames.")
flags.DEFINE_integer(
    "upscale",
    2,
    "Integer nearest-neighbor scale factor for /stream.mjpg (2 -> 640x400).",
)
flags.DEFINE_boolean(
    "online_rl",
    True,
    "Enable autonomous zero-LLM PPO-Clip + GAE updates between episodes.",
)
flags.DEFINE_integer(
    "rl_batch_episodes",
    4,
    "Number of episodes accumulated per online PPO-Clip mini-batch update.",
    lower_bound=1,
)
flags.DEFINE_string(
    "rl_checkpoint_path",
    "models/pop_ppo_stream_live.json",
    "Checkpoint JSON path for persisting online RL generations.",
)
flags.DEFINE_string(
    "history_out",
    "data/stream_rl_history.jsonl",
    "Structured JSONL episode/RL audit log path.",
)
flags.DEFINE_float(
    "rl_kl_beta",
    0.05,
    "KL anchor penalty coefficient pulling online updates toward --model_path.",
)
flags.DEFINE_boolean(
    "rl_gate_enabled",
    True,
    "Require prove-before-promote eval_gate pass when --online_rl=True.",
)

_BROADCAST_W = 1280
_BROADCAST_H = 720
_HEADER_H = 56
_FOOTER_H = 44
_FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
_FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

_RL_LR = 1.5e-4
_RL_CLIP_EPS = 0.2
_RL_VF_COEF = 0.05
_RL_ENT_COEF = 0.01
_RL_EPOCHS = 3
_RL_GAMMA = 0.98
_RL_GAE_LAMBDA = 0.95
_RL_GRAD_CLIP = 0.5
_RL_WEIGHT_DECAY = 1e-4
_RL_KL_BETA = 0.05

_DIR_OFFSETS: dict[str, tuple[int, int]] = {
    "left": (-1, 0),
    "right": (1, 0),
    "up": (0, -1),
    "down": (0, 1),
}

_VIEWER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Prince of Persia — Local 12 FPS PPO</title>
  <style>
    :root {
      --bg: #090d13; --panel: #121823; --border: #243044;
      --text: #e6edf3; --ok: #3fb950; --warn: #d29922;
      --accent: #58a6ff; --purple: #bc8cff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; min-height: 100vh; background: var(--bg); color: var(--text);
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      display: flex; align-items: center; justify-content: center; padding: 16px;
    }
    .shell {
      width: min(980px, 100%); background: var(--panel);
      border: 1px solid var(--border); border-radius: 10px;
      overflow: hidden; box-shadow: 0 14px 40px rgba(0, 0, 0, 0.5);
    }
    .topbar, .hud {
      display: flex; flex-wrap: wrap; align-items: center;
      justify-content: space-between; gap: 8px 14px;
      padding: 10px 14px; border-bottom: 1px solid var(--border); font-size: 13px;
    }
    .hud { border-bottom: none; border-top: 1px solid var(--border); justify-content: flex-start; }
    .title { font-weight: 700; letter-spacing: 0.03em; }
    .status { display: inline-flex; align-items: center; gap: 10px; }
    .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--warn); display: inline-block; }
    .dot.live { background: var(--ok); }
    .link { color: var(--accent); text-decoration: none; font-size: 12px; }
    .stage { background: #000; width: 100%; aspect-ratio: 16 / 10; display: flex; }
    .stage img { width: 100%; height: 100%; object-fit: contain; image-rendering: pixelated; }
    .stat { background: #0c111a; border: 1px solid var(--border); border-radius: 6px; padding: 4px 10px; }
    .stat b { color: var(--accent); }
    .stat b.goal { color: var(--purple); }
    .stat b.zero { color: var(--ok); }
  </style>
</head>
<body>
  <div class="shell">
    <div class="topbar">
      <div class="title">PRINCE OF PERSIA // LOCAL 12 FPS PPO</div>
      <div class="status">
        <a class="link" href="/broadcast">[1280x720 Broadcast View]</a>
        <span id="dot" class="dot"></span>
        <span id="conn">CONNECTING</span>
      </div>
    </div>
    <div class="stage"><img id="stream" src="/stream.mjpg" alt="Local 12 FPS Prince of Persia"></div>
    <div class="hud">
      <div class="stat">Gen: <b id="gen">#1</b></div>
      <div class="stat">Level: <b id="level">-</b></div>
      <div class="stat">Room: <b id="room">-</b></div>
      <div class="stat">HP: <b id="hp">-</b></div>
      <div class="stat">Sword: <b id="sword">-</b></div>
      <div class="stat">Guard HP: <b id="guard">-</b></div>
      <div class="stat">Rooms: <b id="rooms">0</b></div>
      <div class="stat">PPO Goal: <b id="goal" class="goal">-</b></div>
      <div class="stat">Latency: <b id="lat">0.0 ms</b></div>
      <div class="stat">API Calls: <b id="api" class="zero">0</b></div>
      <div class="stat">FPS: <b id="fps">0.0</b></div>
    </div>
  </div>
  <script>
    const img = document.getElementById("stream");
    img.addEventListener("error", () => setTimeout(() => { img.src = "/stream.mjpg?t=" + Date.now(); }, 1000));
    async function pollHud() {
      try {
        const s = await (await fetch("/api/state", { cache: "no-store" })).json();
        const live = Boolean(s.connected);
        document.getElementById("dot").className = "dot " + (live ? "live" : "");
        const fpsStr = typeof s.stream_fps === "number" ? s.stream_fps.toFixed(1) : "0.0";
        document.getElementById("conn").textContent = live ? ("LIVE // GEN #" + (s.generation ?? 1) + " // " + fpsStr + " FPS") : "INITIALIZING";
        document.getElementById("gen").textContent = "#" + (s.generation ?? 1);
        document.getElementById("level").textContent = s.level ?? "-";
        document.getElementById("room").textContent = s.drawn_room ?? "-";
        document.getElementById("hp").textContent = (s.hitp_curr ?? "-") + "/" + (s.hitp_max ?? "-");
        document.getElementById("sword").textContent = s.have_sword ? "YES" : "NO";
        const gAlive = s.guard && s.guard.alive;
        document.getElementById("guard").textContent = gAlive ? (s.guardhp_curr ?? s.guard.hp ?? "-") : "--";
        document.getElementById("rooms").textContent = s.rooms_discovered ?? 0;
        const conf = typeof s.ppo_confidence === "number" ? Math.round(s.ppo_confidence * 100) + "%" : "";
        document.getElementById("goal").textContent = (s.ppo_goal || "-") + (conf ? " (" + conf + ")" : "");
        document.getElementById("lat").textContent = (typeof s.inference_ms === "number" ? s.inference_ms.toFixed(2) : "0.00") + " ms";
        document.getElementById("api").textContent = s.api_calls ?? 0;
        document.getElementById("fps").textContent = fpsStr;
      } catch (_e) {
        document.getElementById("dot").className = "dot";
        document.getElementById("conn").textContent = "DISCONNECTED";
      }
    }
    pollHud();
    setInterval(pollHud, 250);
  </script>
</body>
</html>
"""

_BROADCAST_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Prince of Persia — 1280x720 YouTube Live Broadcast</title>
  <style>
    body {
      margin: 0; min-height: 100vh; background: #05070b; color: #e6edf3;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 14px; gap: 10px;
    }
    .bar { width: min(1280px, 100%); display: flex; justify-content: space-between; font-size: 13px; color: #8b949e; }
    .bar a { color: #58a6ff; text-decoration: none; }
    .frame { width: min(1280px, 100%); aspect-ratio: 16 / 9; border: 1px solid #243044; border-radius: 8px; overflow: hidden; background: #000; }
    .frame img { width: 100%; height: 100%; object-fit: contain; display: block; }
  </style>
</head>
<body>
  <div class="bar">
    <span>1280x720 COMPOSITED BROADCAST STREAM (<code>/broadcast.mjpg</code>)</span>
    <a href="/">[Raw Game View]</a>
  </div>
  <div class="frame">
    <img id="bstream" src="/broadcast.mjpg" alt="1280x720 Broadcast Preview">
  </div>
  <script>
    const bimg = document.getElementById("bstream");
    bimg.addEventListener("error", () => setTimeout(() => { bimg.src = "/broadcast.mjpg?t=" + Date.now(); }, 1000));
  </script>
</body>
</html>
"""


def compute_speed_bonus(cleared: bool, steps: int, max_steps: int) -> float:
  """Computes clear-conditioned speed bonus for a finished episode."""
  if not cleared or max_steps <= 0:
    return 0.0
  return 15.0 * max(0.0, 1.0 - float(steps) / float(max_steps))


def compute_stream_temperature(generation: int) -> float:
  """Returns annealed online-RL sampling temperature for ``generation``."""
  return max(0.05, 0.25 * (0.94 ** max(0, int(generation) - 1)))


def load_or_init_stream_checkpoint(
    base_model_path: str | Path,
    checkpoint_path: str | Path,
) -> tuple[Any, int]:
  """Loads policy and generation from ``checkpoint_path`` or initializes it."""
  ckpt = Path(checkpoint_path)
  if ckpt.is_file():
    data = json.loads(ckpt.read_text(encoding="utf-8"))
    if isinstance(data, Mapping):
      gen = max(1, int(data.get("generation", 1) or 1))
      return policy_from_dict(data), gen
  policy = load_policy(base_model_path)
  save_stream_checkpoint(ckpt, policy, generation=1)
  return policy, 1


def save_stream_checkpoint(
    checkpoint_path: str | Path,
    policy: ActorCriticPolicy,
    generation: int,
) -> Path:
  """Atomically saves ``policy`` weights with ``generation`` metadata."""
  out = Path(checkpoint_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  payload = policy.to_dict(decimals=6)
  payload["generation"] = int(generation)
  payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
  tmp = out.with_suffix(".tmp")
  tmp.write_text(
      json.dumps(payload, separators=(",", ":")),
      encoding="utf-8",
  )
  tmp.replace(out)
  return out


def _clone_policy_arrays(arrays: NumpyPolicyArrays) -> NumpyPolicyArrays:
  """Returns a deep copy of ``NumpyPolicyArrays``."""
  return NumpyPolicyArrays(**{
      k: v.copy() for k, v in arrays.as_dict().items()
  })


def _clone_optimizer(
    opt: AdamWOptimizer, arrays: NumpyPolicyArrays
) -> AdamWOptimizer:
  """Returns a deep copy of ``AdamWOptimizer`` state."""
  cloned = AdamWOptimizer(
      arrays,
      lr=opt.lr,
      weight_decay=opt.weight_decay,
      beta1=opt.beta1,
      beta2=opt.beta2,
      eps=opt.eps,
  )
  cloned.step_count = opt.step_count
  cloned.m = {k: v.copy() for k, v in opt.m.items()}
  cloned.v = {k: v.copy() for k, v in opt.v.items()}
  return cloned


def run_online_ppo_update(
    arrays: NumpyPolicyArrays,
    optimizer: AdamWOptimizer,
    segments: Sequence[Mapping[str, Any]],
    *,
    clip_eps: float = _RL_CLIP_EPS,
    vf_coef: float = _RL_VF_COEF,
    ent_coef: float = _RL_ENT_COEF,
    ref_arrays: NumpyPolicyArrays | None = None,
    kl_beta: float = _RL_KL_BETA,
    epochs: int = _RL_EPOCHS,
    grad_clip: float = _RL_GRAD_CLIP,
    rng: random.Random | None = None,
) -> dict[str, float]:
  """Runs bounded PPO-Clip + GAE epochs over accumulated trajectory segments."""
  all_advs = np.asarray(
      [st["advantage"] for seg in segments for st in seg["steps"]],
      dtype=np.float64,
  )
  total_decisions = int(all_advs.size)
  if total_decisions == 0 or not segments:
    return {
        "pg_loss": 0.0,
        "vf_loss": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "ref_kl": 0.0,
        "clip_frac": 0.0,
        "grad_norm": 0.0,
        "decisions": 0.0,
    }

  if total_decisions > 1:
    adv_mean = float(np.mean(all_advs))
    adv_std = float(np.std(all_advs))
    denom = max(adv_std, 1e-6)
    for seg in segments:
      for st in seg["steps"]:
        st["advantage"] = (float(st["advantage"]) - adv_mean) / denom

  shuffler = rng if rng is not None else random.Random(0)
  seg_indices = list(range(len(segments)))
  inv_batch = 1.0 / float(total_decisions)
  epoch_metrics: dict[str, float] = {}

  for ep_i in range(max(1, epochs)):
    shuffler.shuffle(seg_indices)
    grad_acc = {k: np.zeros_like(v) for k, v in arrays.as_dict().items()}
    m_acc = {
        "pg_loss": 0.0,
        "vf_loss": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "ref_kl": 0.0,
        "clip_frac": 0.0,
        "total_loss": 0.0,
    }
    for idx in seg_indices:
      seg = segments[idx]
      m_seg, g_seg = episode_ppo_loss_and_grads(
          arrays,
          seg["steps"],
          h_init=seg["h_init"],
          clip_eps=clip_eps,
          vf_coef=vf_coef,
          ent_coef=ent_coef,
          ref_arrays=ref_arrays,
          kl_beta=kl_beta,
          loss_scale=inv_batch,
      )
      for k in grad_acc:
        grad_acc[k] += g_seg[k]
      for k in m_acc:
        m_acc[k] += m_seg[k]
    m_acc["clip_frac"] /= float(len(seg_indices))
    grad_norm = optimizer.step(arrays, grad_acc, grad_clip=grad_clip)
    m_acc["grad_norm"] = grad_norm
    m_acc["decisions"] = float(total_decisions)
    epoch_metrics = m_acc
    if ep_i > 0 and m_acc["approx_kl"] > 0.06:
      break

  return epoch_metrics


@lru_cache(maxsize=16)
def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
  """Loads a cached monospace TTF font with default fallback."""
  path = Path(_FONT_BOLD_PATH if bold else _FONT_REG_PATH)
  try:
    if path.is_file():
      return ImageFont.truetype(str(path), size=size)
  except OSError:
    pass
  try:
    return ImageFont.load_default(size=size)
  except TypeError:
    return ImageFont.load_default()


@lru_cache(maxsize=1)
def _base_broadcast_canvas() -> Image.Image:
  """Builds and caches the static 1280x720 dark-mode broadcast layout."""
  canvas = Image.new("RGB", (_BROADCAST_W, _BROADCAST_H), (9, 13, 19))
  draw = ImageDraw.Draw(canvas)

  draw.rectangle([0, 0, _BROADCAST_W, _HEADER_H - 1], fill=(14, 20, 30))
  draw.line([0, _HEADER_H - 1, _BROADCAST_W, _HEADER_H - 1], fill=(36, 48, 68))
  draw.rectangle([0, _BROADCAST_H - _FOOTER_H, _BROADCAST_W, _BROADCAST_H], fill=(14, 20, 30))
  draw.line([0, _BROADCAST_H - _FOOTER_H, _BROADCAST_W, _BROADCAST_H - _FOOTER_H], fill=(36, 48, 68))

  f_hdr = _load_font(19, bold=True)
  draw.text(
      (20, 17),
      "PRINCE OF PERSIA (1989)  •  ZERO-LLM RL AGENT",
      fill=(230, 237, 243),
      font=f_hdr,
  )

  draw.rectangle([11, 65, 11 + 961, 65 + 601], outline=(36, 48, 68), width=1)
  draw.rounded_rectangle(
      [986, 66, 1266, 666],
      radius=8,
      fill=(17, 24, 36),
      outline=(36, 48, 68),
      width=1,
  )
  f_sec = _load_font(12, bold=True)
  draw.text((1000, 76), "VITALS", fill=(139, 148, 158), font=f_sec)
  draw.line([998, 202, 1254, 202], fill=(36, 48, 68))
  draw.text((1000, 210), "NEURAL BRAIN (PPO+GRU)", fill=(139, 148, 158), font=f_sec)
  draw.line([998, 392, 1254, 392], fill=(36, 48, 68))
  draw.text((1000, 400), "FOG-OF-WAR MINIMAP", fill=(139, 148, 158), font=f_sec)
  draw.rounded_rectangle(
      [998, 422, 1254, 654],
      radius=6,
      fill=(9, 13, 19),
      outline=(31, 41, 55),
      width=1,
  )
  return canvas


def _layout_fog_rooms(
    fog_rooms: Mapping[int, Mapping[str, Any]],
    current_room: int,
) -> tuple[
    dict[int, tuple[int, int]],
    list[tuple[tuple[int, int], tuple[int, int]]],
    dict[tuple[int, int], tuple[int, int]],
]:
  """Places discovered rooms on a 2D grid via BFS over ``room_links``."""
  if not fog_rooms:
    if current_room > 0:
      return {current_room: (0, 0)}, [], {}
    return {}, [], {}

  anchor = current_room if current_room in fog_rooms else min(fog_rooms)
  coords: dict[int, tuple[int, int]] = {anchor: (0, 0)}
  occupied: set[tuple[int, int]] = {(0, 0)}
  queue: deque[int] = deque([anchor])
  edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
  unknown_stubs: dict[tuple[int, int], tuple[int, int]] = {}

  while queue:
    rm = queue.popleft()
    gx, gy = coords[rm]
    links = fog_rooms[rm].get("room_links", {})
    for d, (dx, dy) in _DIR_OFFSETS.items():
      nbr = int(links.get(d, 0) or 0)
      if nbr <= 0:
        continue
      target = (gx + dx, gy + dy)
      if nbr in fog_rooms:
        if nbr not in coords:
          if target in occupied:
            for step in range(2, 6):
              cand = (gx + dx * step, gy + dy * step)
              if cand not in occupied:
                target = cand
                break
          coords[nbr] = target
          occupied.add(target)
          queue.append(nbr)
        edges.append(((gx, gy), coords[nbr]))
      elif target not in occupied and target not in unknown_stubs:
        unknown_stubs[target] = (gx, gy)

  for rm in sorted(fog_rooms):
    if rm not in coords:
      max_x = max((x for x, _ in occupied), default=0)
      pos = (max_x + 2, 0)
      coords[rm] = pos
      occupied.add(pos)

  return coords, edges, unknown_stubs


def _draw_minimap(
    draw: ImageDraw.ImageDraw,
    fog_rooms: Mapping[int, Mapping[str, Any]],
    current_room: int,
    rooms_discovered: int,
) -> None:
  """Draws the dynamic Fog-of-War minimap inside ``[998, 422, 1254, 654]``."""
  f_cnt = _load_font(11, bold=True)
  cnt_txt = f"{max(rooms_discovered, len(fog_rooms))} rms"
  cw_txt = draw.textlength(cnt_txt, font=f_cnt)
  draw.text((1254 - cw_txt, 400), cnt_txt, fill=(88, 166, 255), font=f_cnt)

  coords, edges, stubs = _layout_fog_rooms(fog_rooms, current_room)
  all_pts = list(coords.values()) + list(stubs.keys())
  if not all_pts:
    draw.text((1070, 530), "EXPLORING...", fill=(110, 118, 129), font=f_cnt)
    return

  min_x = min(p[0] for p in all_pts)
  max_x = max(p[0] for p in all_pts)
  min_y = min(p[1] for p in all_pts)
  max_y = max(p[1] for p in all_pts)

  span_x = max(1, max_x - min_x + 1)
  span_y = max(1, max_y - min_y + 1)
  box_x0, box_y0, box_w, box_h = 1008, 432, 236, 212
  step_x = min(44.0, box_w / float(span_x))
  step_y = min(32.0, box_h / float(span_y))
  cell_w = max(18, int(step_x * 0.72))
  cell_h = max(14, int(step_y * 0.68))

  grid_w = span_x * step_x
  grid_h = span_y * step_y
  off_x = box_x0 + (box_w - grid_w) / 2.0 + step_x / 2.0
  off_y = box_y0 + (box_h - grid_h) / 2.0 + step_y / 2.0

  def _center(pt: tuple[int, int]) -> tuple[int, int]:
    return (
        int(off_x + (pt[0] - min_x) * step_x),
        int(off_y + (pt[1] - min_y) * step_y),
    )

  for p1, p2 in edges:
    draw.line([_center(p1), _center(p2)], fill=(56, 139, 253), width=2)
  for stub_pt, src_pt in stubs.items():
    draw.line([_center(src_pt), _center(stub_pt)], fill=(48, 54, 61), width=1)

  f_cell = _load_font(10 if cell_w < 26 else 11, bold=True)
  for stub_pt in stubs:
    cx, cy = _center(stub_pt)
    x0, y0 = cx - cell_w // 2, cy - cell_h // 2
    draw.rectangle(
        [x0, y0, x0 + cell_w, y0 + cell_h],
        fill=(13, 17, 23),
        outline=(48, 54, 61),
        width=1,
    )
    draw.text((cx - 3, cy - 6), "?", fill=(110, 118, 129), font=f_cell)

  for rm, pt in coords.items():
    cx, cy = _center(pt)
    x0, y0 = cx - cell_w // 2, cy - cell_h // 2
    is_cur = rm == current_room
    fill_col = (14, 58, 74) if is_cur else (22, 34, 53)
    border_col = (34, 211, 238) if is_cur else (56, 139, 253)
    draw.rectangle(
        [x0, y0, x0 + cell_w, y0 + cell_h],
        fill=fill_col,
        outline=border_col,
        width=2 if is_cur else 1,
    )

    info = fog_rooms.get(rm, {})
    tags: list[tuple[str, tuple[int, int, int]]] = []
    if info.get("swords"):
      tags.append(("S", (250, 204, 21)))
    if info.get("buttons"):
      tags.append(("B", (56, 189, 248)))
    if info.get("exit_doors"):
      tags.append(("E", (63, 185, 80)))
    if info.get("guard_alive"):
      tags.append(("G", (248, 81, 73)))

    if tags:
      tag_str = "".join(t for t, _ in tags[:3])
      tw = draw.textlength(tag_str, font=f_cell)
      tx = int(cx - tw / 2)
      for t, col in tags[:3]:
        draw.text((tx, cy - 6), t, fill=col, font=f_cell)
        tx += int(draw.textlength(t, font=f_cell))
    else:
      rm_txt = str(rm)
      tw = draw.textlength(rm_txt, font=f_cell)
      draw.text(
          (int(cx - tw / 2), cy - 6),
          rm_txt,
          fill=(245, 158, 11) if is_cur else (201, 209, 217),
          font=f_cell,
      )


def render_broadcast_frame(
    rgb_bytes: bytes,
    width: int,
    height: int,
    state: Mapping[str, Any],
    *,
    fog_rooms: Mapping[int, Mapping[str, Any]] | None = None,
    ppo_goal: str = "INIT",
    ppo_probs: Mapping[str, float] | None = None,
    inference_ms: float = 0.0,
    stream_fps: float = 12.0,
    generation: int = 1,
    episode_num: int = 1,
    steps: int = 0,
    deaths: int = 0,
    guards_defeated: int = 0,
    rooms_discovered: int = 0,
    level_clears: int = 0,
    best_steps_by_level: Mapping[int, int] | None = None,
) -> Image.Image:
  """Composites a 1280x720 YouTube-ready broadcast frame from live state."""
  del guards_defeated
  frame = _base_broadcast_canvas().copy()
  game_img = Image.frombytes("RGB", (width, height), rgb_bytes)
  if (width, height) != (960, 600):
    game_img = game_img.resize((960, 600), resample=Image.Resampling.NEAREST)
  frame.paste(game_img, (12, 66))

  draw = ImageDraw.Draw(frame)
  f_badge = _load_font(15, bold=True)
  f_val = _load_font(14, bold=True)
  f_sm = _load_font(12, bold=False)
  f_sm_b = _load_font(12, bold=True)

  right_txt = (
      f"LIVE  •  GEN #{generation}  •  198 KB PPO+GRU  •  0 LLM  •  $0"
  )
  rw = draw.textlength(right_txt, font=f_badge)
  dot_x = int(_BROADCAST_W - 20 - rw - 17)
  draw.ellipse([dot_x, 22, dot_x + 11, 33], fill=(63, 185, 80))
  draw.text((dot_x + 17, 19), right_txt, fill=(195, 210, 225), font=f_badge)

  lvl = int(state.get("level", 1) or 1)
  rm = int(state.get("drawn_room", 0) or 0)
  hp_curr = int(state.get("hitp_curr", 0) or 0)
  hp_max = max(1, int(state.get("hitp_max", 3) or 3))
  has_sword = bool(state.get("have_sword", 0))
  guard = state.get("guard", {})
  guard_alive = bool(isinstance(guard, Mapping) and guard.get("alive"))
  guard_hp = int(state.get("guardhp_curr", 0) or 0) if guard_alive else 0

  draw.text((1000, 98), f"LEVEL {lvl}", fill=(88, 166, 255), font=f_val)
  rm_str = f"ROOM {rm}"
  draw.text(
      (1254 - draw.textlength(rm_str, font=f_val), 98),
      rm_str,
      fill=(230, 237, 243),
      font=f_val,
  )
  draw.text((1000, 124), f"HP {hp_curr}/{hp_max}", fill=(230, 237, 243), font=f_sm_b)
  bar_x = 1074
  seg_w = max(8, min(18, (176 - (hp_max - 1) * 3) // max(1, hp_max)))
  for i in range(min(hp_max, 10)):
    sx0 = bar_x + i * (seg_w + 3)
    col = (248, 81, 73) if i < hp_curr else (36, 48, 68)
    draw.rectangle([sx0, 126, sx0 + seg_w, 138], fill=col)

  draw.text((1000, 150), "SWORD:", fill=(139, 148, 158), font=f_sm)
  draw.text(
      (1056, 150),
      "DRAWN/READY" if has_sword else "UNARMED",
      fill=(63, 185, 80) if has_sword else (139, 148, 158),
      font=f_sm_b,
  )
  draw.text((1000, 173), "GUARD HP:", fill=(139, 148, 158), font=f_sm)
  draw.text(
      (1076, 173),
      f"{guard_hp} HP" if guard_alive else "--",
      fill=(240, 136, 62) if guard_alive else (110, 118, 129),
      font=f_sm_b,
  )

  goal_txt = str(ppo_goal or "INIT").replace("_", " ")
  draw.rounded_rectangle(
      [1000, 232, 1252, 256],
      radius=5,
      fill=(31, 26, 48),
      outline=(188, 140, 255),
      width=1,
  )
  draw.text((1010, 237), goal_txt[:26], fill=(210, 178, 255), font=f_sm_b)

  sorted_probs = sorted(
      (ppo_probs or {}).items(), key=lambda kv: kv[1], reverse=True
  )[:4]
  if not sorted_probs and ppo_goal:
    sorted_probs = [(str(ppo_goal), 1.0)]

  for idx, (cand, prob) in enumerate(sorted_probs):
    y_row = 266 + idx * 24
    short_name = cand.replace("ENTER_EXIT_DOOR", "EXIT_DOOR").replace("_", " ")[:12]
    draw.text((1000, y_row), short_name, fill=(201, 209, 217), font=f_sm)
    bx0, bx1 = 1096, 1206
    draw.rectangle([bx0, y_row + 2, bx1, y_row + 12], fill=(24, 32, 46))
    fill_w = int((bx1 - bx0) * max(0.0, min(1.0, float(prob))))
    if fill_w > 0:
      bar_col = (188, 140, 255) if idx == 0 else (56, 139, 253)
      draw.rectangle([bx0, y_row + 2, bx0 + fill_w, y_row + 12], fill=bar_col)
    pct_txt = f"{int(round(float(prob) * 100)):3d}%"
    draw.text((1214, y_row), pct_txt, fill=(139, 148, 158), font=f_sm)

  draw.text(
      (1000, 368),
      f"LAT {inference_ms:.2f} ms",
      fill=(88, 166, 255),
      font=f_sm_b,
  )
  api_txt = "API CALLS: 0"
  draw.text(
      (1252 - draw.textlength(api_txt, font=f_sm_b), 368),
      api_txt,
      fill=(63, 185, 80),
      font=f_sm_b,
  )

  _draw_minimap(draw, fog_rooms or {}, rm, rooms_discovered)

  best_map = best_steps_by_level or {}
  best_parts = [
      f"L{lv}:{best_map[lv]}" if lv in best_map else f"L{lv}:--"
      for lv in (1, 2, 3, 4)
  ]
  f_foot = _load_font(13, bold=True)
  ticker = (
      f"GEN #{generation}  |  Ep #{episode_num}  |  "
      f"Best {' '.join(best_parts)}  |  Clears: {level_clears}  |  "
      f"Steps: {steps}  |  Deaths: {deaths}  |  {stream_fps:.1f} FPS"
  )
  tw = draw.textlength(ticker, font=f_foot)
  draw.text(
      (max(14, int((_BROADCAST_W - tw) / 2)), _BROADCAST_H - _FOOTER_H + 14),
      ticker,
      fill=(201, 209, 217),
      font=f_foot,
  )
  return frame


class _StopRequested(Exception):
  """Internal exception raised to abort the runner loop cleanly on shutdown."""


class LocalFrameBroker:
  """Thread-safe shared frame and telemetry cache for local 12 FPS streaming."""

  def __init__(
      self,
      target_fps: float = 12.0,
      *,
      online_rl: bool = True,
      generation: int = 1,
  ) -> None:
    self._target_fps = max(0.5, float(target_fps))
    self._online_rl = bool(online_rl)
    self._generation = int(generation)
    self._cond = threading.Condition()
    self._stop = False
    self._runner_active = False
    self._viewers = 0
    self._snapshot_wanted = False
    self._frame_seq = 0
    self._jpeg_bytes: bytes | None = None
    self._broadcast_jpeg: bytes | None = None
    self._state: dict[str, Any] = {}
    self._frame_times: deque[float] = deque(maxlen=24)

    self._ppo_goal = "INIT"
    self._ppo_confidence = 0.0
    self._ppo_probs: dict[str, float] = {}
    self._inference_ms = 0.0
    self._rooms_discovered = 0
    self._best_steps_by_level: dict[int, int] = {}
    self._last_rl_update: dict[str, Any] = {}

  @property
  def target_fps(self) -> float:
    """Returns configured target FPS."""
    return self._target_fps

  @property
  def active_viewers(self) -> int:
    """Returns current number of connected MJPEG viewers."""
    with self._cond:
      return self._viewers

  def set_runner_active(self, active: bool) -> None:
    """Marks whether the simulation runner thread is actively ticking."""
    with self._cond:
      self._runner_active = bool(active)
      if not self._runner_active:
        self._cond.notify_all()

  def should_render(self) -> bool:
    """Returns True when >=1 viewer is connected or a JPEG snapshot is pending."""
    with self._cond:
      return self._viewers > 0 or self._snapshot_wanted

  def stop(self) -> None:
    """Signals all MJPEG stream handlers to exit."""
    with self._cond:
      self._stop = True
      self._runner_active = False
      self._cond.notify_all()

  def add_viewer(self) -> int:
    """Increments the active MJPEG viewer count."""
    with self._cond:
      self._viewers += 1
      self._cond.notify_all()
      return self._viewers

  def remove_viewer(self) -> int:
    """Decrements the active MJPEG viewer count."""
    with self._cond:
      self._viewers = max(0, self._viewers - 1)
      return self._viewers

  def set_generation_info(
      self,
      generation: int,
      best_steps_by_level: Mapping[int, int],
      last_rl_update: Mapping[str, Any] | None = None,
  ) -> None:
    """Updates generation counter, per-level best steps, and last RL metrics."""
    with self._cond:
      self._generation = int(generation)
      self._best_steps_by_level = {
          int(k): int(v) for k, v in best_steps_by_level.items()
      }
      if last_rl_update is not None:
        self._last_rl_update = dict(last_rl_update)

  def update_policy_telemetry(
      self,
      goal: str,
      confidence: float,
      latency_ms: float,
      rooms_discovered: int,
      probs: Mapping[str, float] | None = None,
  ) -> None:
    """Records latest PPO goal, confidence, distribution, and latency."""
    with self._cond:
      self._ppo_goal = str(goal)
      self._ppo_confidence = float(confidence)
      self._ppo_probs = dict(probs or {})
      self._inference_ms = float(latency_ms)
      self._rooms_discovered = max(self._rooms_discovered, int(rooms_discovered))

  def reset_level_telemetry(self) -> None:
    """Resets per-level telemetry counters between episodes."""
    with self._cond:
      self._ppo_goal = "INIT"
      self._ppo_confidence = 0.0
      self._ppo_probs = {}
      self._inference_ms = 0.0
      self._rooms_discovered = 0

  def snapshot_hud_telemetry(
      self,
  ) -> tuple[str, dict[str, float], float, float, int, dict[int, int]]:
    """Returns HUD telemetry tuple atomically."""
    with self._cond:
      return (
          self._ppo_goal,
          dict(self._ppo_probs),
          self._inference_ms,
          round(self._measured_fps_locked(), 2),
          self._generation,
          dict(self._best_steps_by_level),
      )

  def publish_telemetry_only(
      self,
      state: Mapping[str, Any],
      rooms_discovered: int,
  ) -> None:
    """Updates game state and FPS telemetry without rendering or JPEG encoding."""
    now = time.monotonic()
    with self._cond:
      self._state = dict(state)
      self._rooms_discovered = max(self._rooms_discovered, int(rooms_discovered))
      self._frame_times.append(now)

  def push_frame(
      self,
      jpeg_bytes: bytes,
      broadcast_jpeg: bytes,
      state: Mapping[str, Any],
      rooms_discovered: int,
  ) -> None:
    """Publishes freshly rendered raw and 1280x720 broadcast JPEG frames."""
    now = time.monotonic()
    with self._cond:
      self._jpeg_bytes = jpeg_bytes
      self._broadcast_jpeg = broadcast_jpeg
      self._state = dict(state)
      self._rooms_discovered = max(self._rooms_discovered, int(rooms_discovered))
      self._snapshot_wanted = False
      self._frame_seq += 1
      self._frame_times.append(now)
      self._cond.notify_all()

  def _measured_fps_locked(self) -> float:
    """Computes recent frame delivery FPS while holding ``self._cond``."""
    if len(self._frame_times) < 2:
      return 0.0
    span = self._frame_times[-1] - self._frame_times[0]
    if span <= 0.0:
      return 0.0
    return (len(self._frame_times) - 1) / span

  def health_payload(self) -> dict[str, Any]:
    """Returns JSON health summary."""
    with self._cond:
      return {
          "ok": True,
          "mode": "local_headless",
          "online_rl": self._online_rl,
          "generation": self._generation,
          "best_steps_by_level": {
              str(k): v for k, v in sorted(self._best_steps_by_level.items())
          },
          "last_rl_update": dict(self._last_rl_update),
          "viewers": self._viewers,
          "fps": round(self._measured_fps_locked(), 2),
          "target_fps": self._target_fps,
          "connected": self._jpeg_bytes is not None,
          "frame_seq": self._frame_seq,
      }

  def get_state(self) -> dict[str, Any]:
    """Returns latest game state merged with PPO, RL, and stream telemetry."""
    with self._cond:
      payload = dict(self._state)
      payload.update({
          "connected": self._jpeg_bytes is not None,
          "online_rl": self._online_rl,
          "generation": self._generation,
          "best_steps_by_level": {
              str(k): v for k, v in sorted(self._best_steps_by_level.items())
          },
          "last_rl_update": dict(self._last_rl_update),
          "viewers": self._viewers,
          "stream_fps": round(self._measured_fps_locked(), 2),
          "target_fps": self._target_fps,
          "frame_seq": self._frame_seq,
          "rooms_discovered": self._rooms_discovered,
          "ppo_goal": self._ppo_goal,
          "ppo_confidence": round(self._ppo_confidence, 4),
          "ppo_probs": dict(self._ppo_probs),
          "inference_ms": round(self._inference_ms, 3),
          "api_calls": 0,
      })
      return payload

  def get_jpeg(self, *, broadcast: bool = False) -> bytes | None:
    """Returns latest raw or 1280x720 broadcast JPEG frame bytes."""
    with self._cond:
      return self._broadcast_jpeg if broadcast else self._jpeg_bytes

  def request_fresh_jpeg(
      self, *, broadcast: bool = False, timeout_s: float = 0.6
  ) -> bytes | None:
    """Returns a live JPEG, triggering an on-demand render when idle at 0 viewers."""
    with self._cond:
      if self._viewers > 0 or not self._runner_active or self._stop:
        return self._broadcast_jpeg if broadcast else self._jpeg_bytes
      start_seq = self._frame_seq
      self._snapshot_wanted = True
      deadline = time.monotonic() + max(0.05, float(timeout_s))
      while (
          not self._stop
          and self._runner_active
          and self._frame_seq <= start_seq
      ):
        rem = deadline - time.monotonic()
        if rem <= 0.0:
          break
        self._cond.wait(timeout=rem)
      return self._broadcast_jpeg if broadcast else self._jpeg_bytes

  def wait_for_frame(
      self, last_seq: int, *, broadcast: bool = False, timeout_s: float = 1.0
  ) -> tuple[int, bytes | None, bool]:
    """Waits until a newer frame than ``last_seq`` is available or stopped."""
    with self._cond:
      if not self._stop and self._frame_seq <= last_seq:
        self._cond.wait(timeout=timeout_s)
      data = self._broadcast_jpeg if broadcast else self._jpeg_bytes
      return self._frame_seq, data, self._stop


class TelemetryPolicyProxy:
  """Wraps a student policy/recorder to publish decision telemetry to HUD."""

  def __init__(self, policy: Any, broker: LocalFrameBroker) -> None:
    self._policy = policy
    self._broker = broker
    self.last_room: int = -1
    self.last_goal: str = ""

  def reset_memory(self) -> None:
    """Resets the recurrent hidden state."""
    self.last_room = -1
    self.last_goal = ""
    self._policy.reset_memory()

  def decide(
      self,
      state: Mapping[str, Any],
      fog: Any,
      goals: Mapping[str, str],
      **kwargs: Any,
  ) -> Any:
    """Forwards ``decide`` and publishes PPO goal, probs, and latency."""
    decision = self._policy.decide(state, fog, goals, **kwargs)
    self.last_room = int(state.get("drawn_room", 0) or 0)
    self.last_goal = str(decision.goal)
    self._broker.update_policy_telemetry(
        goal=decision.goal,
        confidence=decision.confidence,
        latency_ms=decision.latency_ms,
        rooms_discovered=len(getattr(fog, "rooms", ())),
        probs=getattr(decision, "probs", None),
    )
    return decision


_SKILL_TO_FORCED_GOAL: dict[str, str] = {
    "fight_guard": "FIGHT_GUARD",
    "drink_potion": "DRINK_POTION",
    "pickup": "PICKUP_SWORD",
    "enter_exit_door": "ENTER_EXIT_DOOR",
}


class _StreamBridgeProxy(_TrainingBridgeProxy):
  """Records failed skills, death rooms, and latest state during episodes."""

  def __init__(
      self,
      bridge: HeadlessPiBridge,
      recorder: Any,
      *,
      broker: LocalFrameBroker | None = None,
      fog: simple_agent.SimpleFogMap | None = None,
      policy_proxy: TelemetryPolicyProxy | None = None,
  ) -> None:
    super().__init__(bridge, recorder)
    self._broker = broker
    self._fog = fog
    self._policy_proxy = policy_proxy
    self.failed_skills: Counter[str] = Counter()
    self.death_rooms: list[int] = []
    self.latest_state: dict[str, Any] = {}
    self.restarted_on_turn: bool = False

  def get_state(self) -> dict[str, Any]:
    st = self._bridge.get_state()
    if isinstance(st, Mapping):
      self.latest_state = dict(st)
    return st

  def send_macro(self, macro: str) -> dict[str, Any]:
    res = super().send_macro(macro)
    if macro == "restart_level":
      self.restarted_on_turn = True
    return res

  def _sync_forced_hud_goal(self, skill: str) -> None:
    if self._broker is None or not self.latest_state:
      return
    forced_goal: str | None = None
    if self.latest_state.get("grid"):
      goals = simple_agent.available_goals(self.latest_state, self._fog)
      if len(goals) == 1:
        forced_goal = next(iter(goals))
    if forced_goal is None and skill in _SKILL_TO_FORCED_GOAL:
      forced_goal = _SKILL_TO_FORCED_GOAL[skill]
    if forced_goal is None:
      return
    cur_rm = int(self.latest_state.get("drawn_room", 0) or 0)
    if (
        self._policy_proxy is not None
        and self._policy_proxy.last_room == cur_rm
        and self._policy_proxy.last_goal == forced_goal
    ):
      return
    rooms_n = len(self._fog.rooms) if self._fog is not None else 0
    self._broker.update_policy_telemetry(
        goal=forced_goal,
        confidence=1.0,
        latency_ms=0.0,
        rooms_discovered=rooms_n,
        probs={forced_goal: 1.0},
    )

  def send_skill(self, skill: str, **kwargs: Any) -> dict[str, Any]:
    self._sync_forced_hud_goal(skill)
    res = super().send_skill(skill, **kwargs)
    status = str(res.get("status", "") or "") if isinstance(res, Mapping) else ""
    low = status.lower()
    if low.startswith(("failed:", "timeout", "skipped:")) or any(
        t in low
        for t in ("max_retries", "wall_blocked", "unsafe_drop_aborted", "did_not_drop")
    ):
      self.failed_skills[f"{skill}:{status}"] += 1
    st = res.get("state") if isinstance(res, Mapping) else None
    if isinstance(st, Mapping):
      self.latest_state = dict(st)
      if not st.get("kid", {}).get("alive", True):
        rm = int(st.get("drawn_room", 0) or 0)
        if rm > 0:
          self.death_rooms.append(rm)
    return res


def make_stream_reward_fn(
    bridge_proxy: Any,
    recorder: Any,
    fallback_fog: Any,
    initial_room: int = 0,
) -> Callable[..., float]:
  """Builds per-turn reward callback with dead-end revisit and exit gating."""
  cur_room = int(initial_room or 0)
  pre_open_exit_with_sword = False

  def _reward_fn(**kwargs: Any) -> float:
    nonlocal cur_room, pre_open_exit_with_sword
    if getattr(bridge_proxy, "restarted_on_turn", False):
      cur_room = 0
      pre_open_exit_with_sword = False
      bridge_proxy.restarted_on_turn = False

    st = getattr(bridge_proxy, "latest_state", None) or {}
    dst_rm = int(st.get("drawn_room", 0) or 0)
    have_sword = bool(st.get("have_sword", 0))
    fog = getattr(recorder, "_last_fog", None) or fallback_fog

    moved_room = dst_rm > 0 and cur_room > 0 and dst_rm != cur_room
    dead_end_revisit = bool(
        not bool(kwargs.get("new_room", False))
        and moved_room
        and fog is not None
        and fog.is_known_dead_end(dst_rm, have_sword=have_sword)
    )

    reward = ppo_reward(
        **kwargs,
        dead_end_revisit=dead_end_revisit,
        open_exit_known_with_sword=pre_open_exit_with_sword,
    )

    cur_room = dst_rm
    has_open_exit = False
    if fog is not None:
      has_open_exit = any(
          bool(is_open)
          for info in getattr(fog, "rooms", {}).values()
          for _, _, is_open in info.get("exit_doors", ())
      )
    if not has_open_exit:
      has_open_exit = any(
          g.get("type") == "exit_door" and bool(g.get("is_open"))
          for g in st.get("gates", ())
          if isinstance(g, Mapping)
      )
    pre_open_exit_with_sword = bool(have_sword and has_open_exit)
    return reward

  return _reward_fn


def encode_rgb_to_jpeg(
    rgb_bytes: bytes,
    width: int,
    height: int,
    *,
    upscale: int = 2,
    jpeg_quality: int = 85,
) -> bytes:
  """Encodes packed RGB24 bytes into a crisp nearest-neighbor upscaled JPEG."""
  img = Image.frombytes("RGB", (width, height), rgb_bytes)
  if upscale > 1:
    img = img.resize(
        (width * upscale, height * upscale),
        resample=Image.Resampling.NEAREST,
    )
  buf = io.BytesIO()
  img.save(buf, format="JPEG", quality=max(1, min(95, jpeg_quality)))
  return buf.getvalue()


class LocalLiveStreamHandler(BaseHTTPRequestHandler):
  """HTTP request handler serving raw and 1280x720 broadcast endpoints."""

  protocol_version = "HTTP/1.1"

  def __init__(
      self, *args: Any, broker: LocalFrameBroker, **kwargs: Any
  ) -> None:
    self._broker = broker
    super().__init__(*args, **kwargs)

  def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
    logging.debug("HTTP %s - %s", self.client_address[0], format % args)

  def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
    self.send_response(status)
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
    self.end_headers()
    self.wfile.write(body)

  def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
    self._send_bytes(
        status, "application/json", json.dumps(payload).encode("utf-8")
    )

  def _stream_mjpg(self, *, broadcast: bool = False) -> None:
    self.close_connection = True
    self.send_response(200)
    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
    self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
    self.send_header("Connection", "close")
    self.end_headers()

    self._broker.add_viewer()
    last_seq = 0
    try:
      while True:
        seq, jpeg_bytes, stopped = self._broker.wait_for_frame(
            last_seq, broadcast=broadcast, timeout_s=1.0
        )
        if stopped:
          break
        if jpeg_bytes is None or seq == last_seq:
          continue
        last_seq = seq
        header = (
            f"--frame\r\n"
            f"Content-Type: image/jpeg\r\n"
            f"Content-Length: {len(jpeg_bytes)}\r\n\r\n"
        ).encode("ascii")
        self.wfile.write(header)
        self.wfile.write(jpeg_bytes)
        self.wfile.write(b"\r\n")
        self.wfile.flush()
    except (BrokenPipeError, ConnectionResetError, OSError):
      pass
    finally:
      self._broker.remove_viewer()

  def do_GET(self) -> None:
    path = self.path.split("?", 1)[0]
    if path == "/":
      self._send_bytes(
          200, "text/html; charset=utf-8", _VIEWER_HTML.encode("utf-8")
      )
    elif path == "/broadcast":
      self._send_bytes(
          200, "text/html; charset=utf-8", _BROADCAST_HTML.encode("utf-8")
      )
    elif path == "/health":
      self._send_json(200, self._broker.health_payload())
    elif path == "/api/state":
      self._send_json(200, self._broker.get_state())
    elif path in ("/frame.jpg", "/broadcast.jpg"):
      data = self._broker.request_fresh_jpeg(
          broadcast=(path == "/broadcast.jpg")
      )
      if data is None:
        self._send_json(503, {"ok": False, "error": "frame not ready"})
      else:
        self._send_bytes(200, "image/jpeg", data)
    elif path in ("/stream.mjpg", "/broadcast.mjpg"):
      self._stream_mjpg(broadcast=(path == "/broadcast.mjpg"))
    else:
      self._send_json(404, {"ok": False, "error": "not found"})


class LocalLiveStreamServer(ThreadingHTTPServer):
  """Threaded HTTP server for the local 12 FPS showcase."""

  allow_reuse_address = True
  daemon_threads = True


class LocalPPOSimRunner:
  """Continuous Level 1..4 headless PPO showcase with optional online RL."""

  def __init__(
      self,
      broker: LocalFrameBroker,
      model_path: str | Path,
      levels: Sequence[int] = (1, 2, 3, 4),
      fps: float = 12.0,
      max_steps: int = 260,
      jpeg_quality: int = 85,
      upscale: int = 2,
      *,
      online_rl: bool = True,
      rl_batch_episodes: int = 4,
      rl_checkpoint_path: str | Path = "models/pop_ppo_stream_live.json",
      history_out: str | Path = "data/stream_rl_history.jsonl",
      rl_kl_beta: float = _RL_KL_BETA,
      rl_gate_enabled: bool = True,
      seed: int = 42,
  ) -> None:
    """Initializes the headless SDLPoP environment, policy, and RL state."""
    self._broker = broker
    self._levels = [int(x) for x in levels] or [1, 2, 3, 4]
    self._interval_s = 1.0 / max(0.5, float(fps))
    self._max_steps = int(max_steps)
    self._jpeg_quality = int(jpeg_quality)
    self._upscale = max(1, int(upscale))

    self._online_rl = bool(online_rl)
    self._rl_batch_episodes = max(1, int(rl_batch_episodes))
    self._rl_checkpoint_path = Path(rl_checkpoint_path)
    self._history_out = Path(history_out)
    self._rl_kl_beta = max(0.0, float(rl_kl_beta))
    self._rl_gate_enabled = bool(rl_gate_enabled and self._online_rl)
    self._champion_baseline: GateResult | None = None
    self._rng = random.Random(seed)

    self._stop_event = threading.Event()
    self._env = HeadlessSDLPoPEnv(render_enabled=True)
    base_policy = load_policy(model_path)
    if self._online_rl and isinstance(base_policy, ActorCriticPolicy):
      self._policy, self._generation = load_or_init_stream_checkpoint(
          model_path, self._rl_checkpoint_path
      )
    else:
      self._policy = base_policy
      self._generation = 1
      if not isinstance(self._policy, ActorCriticPolicy):
        self._online_rl = False

    if isinstance(base_policy, ActorCriticPolicy) and isinstance(
        self._policy, ActorCriticPolicy
    ):
      self._ref_arrays: NumpyPolicyArrays | None = NumpyPolicyArrays.from_policy(
          base_policy
      )
      self._arrays: NumpyPolicyArrays | None = NumpyPolicyArrays.from_policy(
          self._policy
      )
      self._optimizer: AdamWOptimizer | None = AdamWOptimizer(
          self._arrays, lr=_RL_LR, weight_decay=_RL_WEIGHT_DECAY
      )
    else:
      self._ref_arrays = None
      self._arrays = None
      self._optimizer = None
    self._bridge = HeadlessPiBridge(
        env=self._env,
        start_level=self._levels[0],
        auto_advance_level=True,
    )

    self._live_fog = simple_agent.SimpleFogMap()
    self._episode_num = 1
    self._ep_steps = 0
    self._ep_deaths = 0
    self._ep_guards = 0
    self._level_clears = 0
    self._best_steps_by_level: dict[int, int] = {}
    self._last_rl_metrics: dict[str, Any] = {}
    self._seed_history_stats()
    self._broker.set_generation_info(
        self._generation, self._best_steps_by_level, self._last_rl_metrics
    )

    self._prev_kid_alive = True
    self._prev_guard_room = 0
    self._prev_guard_alive = False
    self._prev_level = self._levels[0]
    self._next_tick_at = 0.0
    self._render_enabled = True

    self._env.set_tick_callback(self._on_tick)
    self._capture_and_publish(pace=False, force_render=True)
    if self._broker.active_viewers == 0:
      self._env.set_render_enabled(False)
      self._render_enabled = False
    self._thread = threading.Thread(
        target=self._run_loop,
        name="local-ppo-12fps",
        daemon=True,
    )

  @property
  def env(self) -> HeadlessSDLPoPEnv:
    """Returns the underlying ``HeadlessSDLPoPEnv``."""
    return self._env

  def _seed_history_stats(self) -> None:
    if not self._history_out.is_file():
      return
    try:
      for line in self._history_out.read_text(encoding="utf-8").splitlines():
        if not line.strip():
          continue
        row = json.loads(line)
        ep = int(row.get("episode", 0) or 0)
        if ep >= self._episode_num:
          self._episode_num = ep + 1
        if row.get("cleared"):
          self._level_clears += 1
          lvl = int(row.get("level", 0) or 0)
          st = int(row.get("steps", 0) or 0)
          if lvl > 0 and st > 0:
            prev = self._best_steps_by_level.get(lvl)
            if prev is None or st < prev:
              self._best_steps_by_level[lvl] = st
    except Exception as exc:
      logging.warning("Could not parse prior stream RL history: %s", exc)

  def start(self) -> None:
    """Starts the background 12 FPS PPO simulation thread."""
    self._broker.set_runner_active(True)
    self._next_tick_at = time.monotonic() + self._interval_s
    self._thread.start()

  def stop(self) -> None:
    """Stops the simulation thread and releases the bridge."""
    self._stop_event.set()
    self._broker.stop()
    if self._thread.is_alive():
      self._thread.join(timeout=3.0)
    self._bridge.close()

  def _reset_episode_tracking(self, level: int) -> None:
    self._live_fog = simple_agent.SimpleFogMap()
    self._ep_steps = 0
    self._ep_deaths = 0
    self._ep_guards = 0
    self._prev_kid_alive = True
    self._prev_guard_room = 0
    self._prev_guard_alive = False
    self._prev_level = level

  def _update_episode_metrics(self, state: Mapping[str, Any]) -> None:
    lvl = int(state.get("level", 1) or 1)
    if lvl != self._prev_level:
      self._live_fog = simple_agent.SimpleFogMap()
      self._prev_level = lvl
      self._prev_kid_alive = True
      self._prev_guard_alive = False
      self._prev_guard_room = 0

    kid = state.get("kid", {})
    kid_alive = bool(isinstance(kid, Mapping) and kid.get("alive", True))
    died_now = self._prev_kid_alive and not kid_alive
    if died_now:
      self._ep_deaths += 1
    self._prev_kid_alive = kid_alive

    guard = state.get("guard", {})
    g_alive = bool(isinstance(guard, Mapping) and guard.get("alive", False))
    g_rm = int(guard.get("room", 0) or 0) if isinstance(guard, Mapping) else 0
    if (
        self._prev_guard_alive
        and not g_alive
        and g_rm == self._prev_guard_room
        and kid_alive
    ):
      self._ep_guards += 1
    self._prev_guard_alive = g_alive
    self._prev_guard_room = g_rm

    self._ep_steps += 1
    self._live_fog.observe(state, died=died_now)

  def _capture_and_publish(
      self, *, pace: bool, force_render: bool = False
  ) -> None:
    need_render = force_render or self._broker.should_render()
    state = self._env.get_state()
    self._update_episode_metrics(state)

    if need_render:
      if not self._render_enabled:
        self._env.set_render_enabled(True)
        self._render_enabled = True
        self._broker.publish_telemetry_only(state, len(self._live_fog.rooms))
      else:
        rgb, w, h = self._env.get_framebuffer_rgb()
        raw_jpeg = encode_rgb_to_jpeg(
            rgb,
            w,
            h,
            upscale=self._upscale,
            jpeg_quality=self._jpeg_quality,
        )
        goal, probs, inf_ms, measured_fps, gen, best_map = (
            self._broker.snapshot_hud_telemetry()
        )
        bc_img = render_broadcast_frame(
            rgb,
            w,
            h,
            state,
            fog_rooms=self._live_fog.rooms,
            ppo_goal=goal,
            ppo_probs=probs,
            inference_ms=inf_ms,
            stream_fps=measured_fps or self._broker.target_fps,
            generation=gen,
            episode_num=self._episode_num,
            steps=self._ep_steps,
            deaths=self._ep_deaths,
            guards_defeated=self._ep_guards,
            rooms_discovered=len(self._live_fog.rooms),
            level_clears=self._level_clears,
            best_steps_by_level=best_map,
        )
        bc_buf = io.BytesIO()
        bc_img.save(
            bc_buf,
            format="JPEG",
            quality=max(1, min(95, self._jpeg_quality)),
        )
        self._broker.push_frame(
            raw_jpeg, bc_buf.getvalue(), state, len(self._live_fog.rooms)
        )
    else:
      if self._render_enabled:
        self._env.set_render_enabled(False)
        self._render_enabled = False
      self._broker.publish_telemetry_only(state, len(self._live_fog.rooms))

    if pace:
      now = time.monotonic()
      if self._next_tick_at <= 0.0 or now - self._next_tick_at > 0.35:
        self._next_tick_at = now
      delay = self._next_tick_at - now
      if delay > 0.0:
        self._stop_event.wait(timeout=delay)
      self._next_tick_at += self._interval_s

  def _on_tick(self) -> None:
    if self._stop_event.is_set():
      raise _StopRequested()
    self._capture_and_publish(pace=True)
    if self._stop_event.is_set():
      raise _StopRequested()

  def _append_history(self, record: Mapping[str, Any]) -> None:
    self._history_out.parent.mkdir(parents=True, exist_ok=True)
    with self._history_out.open("a", encoding="utf-8") as fh:
      fh.write(json.dumps(record, separators=(",", ":")) + "\n")

  def _run_loop(self) -> None:
    idx = max(0, self._episode_num - 1)
    pending_segments: list[dict[str, Any]] = []
    batch_episodes = 0
    orig_sleep = time.sleep
    runner_tid = threading.get_ident()

    def _thread_scoped_sleep(sec: float) -> None:
      if threading.get_ident() == runner_tid:
        self._bridge.advance_seconds(sec)
      else:
        orig_sleep(sec)

    time.sleep = _thread_scoped_sleep  # type: ignore[assignment]
    try:
      while not self._stop_event.is_set():
        lvl = self._levels[idx % len(self._levels)]
        self._episode_num = idx + 1
        self._reset_episode_tracking(lvl)
        self._broker.reset_level_telemetry()
        self._bridge.reset(lvl)

        if self._online_rl and self._arrays is not None:
          recorder: RolloutRecorder | None = RolloutRecorder(
              arrays=self._arrays,
              feature_dim=self._policy.feature_dim,
              mem_dim=self._policy.mem_dim,
              rng=self._rng,
              bridge=self._bridge,
              current_level=lvl,
              capture_archive=False,
          )
          recorder.reset_memory(None)
        else:
          recorder = None
          self._policy.reset_memory()
        policy_proxy = TelemetryPolicyProxy(
            recorder if (self._online_rl and recorder is not None) else self._policy,
            self._broker,
        )
        bridge_proxy = _StreamBridgeProxy(
            self._bridge,
            recorder,
            broker=self._broker,
            fog=self._live_fog,
            policy_proxy=policy_proxy,
        )
        init_room = int(self._bridge.get_state().get("drawn_room", 0) or 0)
        reward_fn = (
            make_stream_reward_fn(
                bridge_proxy, recorder, self._live_fog, initial_room=init_room
            )
            if self._online_rl
            else None
        )
        ep_temp = (
            compute_stream_temperature(self._generation)
            if self._online_rl
            else 0.2
        )
        traj: list[dict[str, Any]] = []

        def _on_goal_selected(
            goal: str,
            skill: str,
            probs: dict[str, float],
            confidence: float,
            latency_ms: float,
        ) -> None:
          del skill
          self._broker.update_policy_telemetry(
              goal=goal,
              confidence=confidence,
              latency_ms=latency_ms,
              rooms_discovered=len(self._live_fog.rooms),
              probs=probs,
          )

        summary = simple_agent.run_episode(
            bridge_proxy,
            client=None,
            max_steps=self._max_steps,
            memory_path="",
            use_quicksave=False,
            student_policy=policy_proxy,
            student_margin=0.0,
            student_temperature=ep_temp,
            student_rng=self._rng,
            rl_trajectory_out=traj if self._online_rl else None,
            reward_fn=reward_fn,
            adaptive_temp=True,
            on_goal_selected=_on_goal_selected,
        )

        cleared = bool(summary.get("cleared"))
        steps = int(summary.get("motor_steps", 0) or 0)
        deaths = int(summary.get("deaths", 0) or 0)
        guards = int(summary.get("guards_defeated", 0) or 0)
        rooms_visited = list(summary.get("visited_rooms", ()))
        if cleared:
          self._level_clears += 1
          prev_best = self._best_steps_by_level.get(lvl)
          if prev_best is None or steps < prev_best:
            self._best_steps_by_level[lvl] = steps

        speed_bonus = compute_speed_bonus(cleared, steps, self._max_steps)
        if traj and speed_bonus > 0.0:
          traj[-1]["reward"] = float(traj[-1].get("reward", 0.0)) + speed_bonus
        total_reward = sum(float(step.get("reward", 0.0)) for step in traj)

        if self._online_rl:
          pending_segments.extend(
              _build_bptt_segments(
                  recorder, traj, gamma=_RL_GAMMA, gae_lambda=_RL_GAE_LAMBDA
              )
          )
          batch_episodes += 1
          if batch_episodes >= self._rl_batch_episodes:
            if pending_segments:
              if self._rl_gate_enabled:
                if self._champion_baseline is None:
                  try:
                    self._champion_baseline = evaluate_policy_gate(
                        self._policy,
                        self._levels,
                        episodes_per_level=2,
                        max_steps=max(200, self._max_steps),
                        temperature=0.2,
                        seed=42,
                    )
                  finally:
                    self._env.set_render_enabled(self._render_enabled)
                cand_arrays = _clone_policy_arrays(self._arrays)
                cand_optimizer = _clone_optimizer(self._optimizer, cand_arrays)
                metrics = run_online_ppo_update(
                    cand_arrays,
                    cand_optimizer,
                    pending_segments,
                    ref_arrays=self._ref_arrays,
                    kl_beta=self._rl_kl_beta,
                    rng=self._rng,
                )
                cand_policy = ActorCriticPolicy(
                    self._policy.to_dict(decimals=12)
                )
                cand_arrays.sync_to_policy(cand_policy)
                try:
                  gate = evaluate_policy_gate(
                      cand_policy,
                      self._levels,
                      episodes_per_level=2,
                      max_steps=max(200, self._max_steps),
                      temperature=0.2,
                      seed=42,
                      baseline=self._champion_baseline,
                  )
                finally:
                  self._env.set_render_enabled(self._render_enabled)
                if gate.passed:
                  self._arrays = cand_arrays
                  self._optimizer = cand_optimizer
                  self._arrays.sync_to_policy(self._policy)
                  self._champion_baseline = gate
                  self._generation += 1
                  save_stream_checkpoint(
                      self._rl_checkpoint_path, self._policy, self._generation
                  )
                  gate_status = "PROMOTED"
                else:
                  gate_status = "REJECTED"
                self._last_rl_metrics = {
                    "generation": self._generation,
                    "approx_kl": round(metrics.get("approx_kl", 0.0), 5),
                    "ref_kl": round(metrics.get("ref_kl", 0.0), 5),
                    "entropy": round(metrics.get("entropy", 0.0), 5),
                    "pg_loss": round(metrics.get("pg_loss", 0.0), 5),
                    "vf_loss": round(metrics.get("vf_loss", 0.0), 5),
                    "decisions": int(metrics.get("decisions", 0)),
                    "gate_status": gate_status,
                    "gate_clear_rate": round(gate.overall_clear_rate, 4),
                    "gate_avg_deaths": round(gate.avg_deaths, 4),
                    "gate_reason": gate.reason,
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                }
                logging.info(
                    "Eval gate %s gen=%d clear=%.3f deaths=%.2f (%s)",
                    gate_status,
                    self._generation,
                    gate.overall_clear_rate,
                    gate.avg_deaths,
                    gate.reason,
                )
              else:
                metrics = run_online_ppo_update(
                    self._arrays,
                    self._optimizer,
                    pending_segments,
                    ref_arrays=self._ref_arrays,
                    kl_beta=self._rl_kl_beta,
                    rng=self._rng,
                )
                self._arrays.sync_to_policy(self._policy)
                self._generation += 1
                save_stream_checkpoint(
                    self._rl_checkpoint_path, self._policy, self._generation
                )
                self._last_rl_metrics = {
                    "generation": self._generation,
                    "approx_kl": round(metrics.get("approx_kl", 0.0), 5),
                    "ref_kl": round(metrics.get("ref_kl", 0.0), 5),
                    "entropy": round(metrics.get("entropy", 0.0), 5),
                    "pg_loss": round(metrics.get("pg_loss", 0.0), 5),
                    "vf_loss": round(metrics.get("vf_loss", 0.0), 5),
                    "decisions": int(metrics.get("decisions", 0)),
                    "gate_status": "PROMOTED",
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                }
            pending_segments.clear()
            batch_episodes = 0

        self._broker.set_generation_info(
            self._generation,
            self._best_steps_by_level,
            self._last_rl_metrics,
        )

        failed_top3 = [
            {"skill": k, "count": int(v)}
            for k, v in bridge_proxy.failed_skills.most_common(3)
        ]
        self._append_history({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "generation": self._generation,
            "episode": self._episode_num,
            "level": lvl,
            "cleared": cleared,
            "steps": steps,
            "deaths": deaths,
            "guards": guards,
            "rooms_visited": rooms_visited,
            "total_reward": round(total_reward, 3),
            "speed_bonus": round(speed_bonus, 3),
            "failed_skills_top3": failed_top3,
            "death_rooms": sorted(set(bridge_proxy.death_rooms)),
            "best_steps_by_level": {
                str(k): v for k, v in sorted(self._best_steps_by_level.items())
            },
            "kl_div": float(self._last_rl_metrics.get("approx_kl", 0.0)),
            "entropy": float(self._last_rl_metrics.get("entropy", 0.0)),
            "gate_status": str(self._last_rl_metrics.get("gate_status", "")),
        })
        logging.info(
            "Local PPO gen=%d ep=%d L%d: cleared=%s steps=%d rooms=%d deaths=%d bonus=%.2f",
            self._generation,
            self._episode_num,
            lvl,
            cleared,
            steps,
            len(rooms_visited),
            deaths,
            speed_bonus,
        )
        idx += 1
    except _StopRequested:
      logging.info("Local PPO showcase stopped cleanly.")
    except Exception:
      logging.exception("Local PPO showcase thread failed.")
    finally:
      time.sleep = orig_sleep  # type: ignore[assignment]


def create_local_stream_app(
    host: str = "0.0.0.0",
    port: int = 8089,
    model_path: str | Path = "models/pop_ppo_l1234.json",
    levels: Sequence[int] = (1, 2, 3, 4),
    fps: float = 12.0,
    max_steps: int = 260,
    jpeg_quality: int = 85,
    upscale: int = 2,
    *,
    online_rl: bool = True,
    rl_batch_episodes: int = 4,
    rl_checkpoint_path: str | Path = "models/pop_ppo_stream_live.json",
    history_out: str | Path = "data/stream_rl_history.jsonl",
    rl_kl_beta: float = _RL_KL_BETA,
    rl_gate_enabled: bool = True,
) -> tuple[LocalLiveStreamServer, LocalFrameBroker, LocalPPOSimRunner]:
  """Creates the HTTP server, frame broker, and 12 FPS PPO runner."""
  broker = LocalFrameBroker(target_fps=fps, online_rl=online_rl)
  runner = LocalPPOSimRunner(
      broker=broker,
      model_path=model_path,
      levels=levels,
      fps=fps,
      max_steps=max_steps,
      jpeg_quality=jpeg_quality,
      upscale=upscale,
      online_rl=online_rl,
      rl_batch_episodes=rl_batch_episodes,
      rl_checkpoint_path=rl_checkpoint_path,
      history_out=history_out,
      rl_kl_beta=rl_kl_beta,
      rl_gate_enabled=rl_gate_enabled,
  )
  handler_cls = partial(LocalLiveStreamHandler, broker=broker)
  server = LocalLiveStreamServer((host, port), handler_cls)
  return server, broker, runner


def main(argv: list[str]) -> None:
  """Starts the local 12 FPS PPO stream server until interrupted."""
  del argv
  levels = [int(x.strip()) for x in FLAGS.levels.split(",") if x.strip()]
  server, _broker, runner = create_local_stream_app(
      host=FLAGS.host,
      port=FLAGS.port,
      model_path=FLAGS.model_path,
      levels=levels,
      fps=FLAGS.fps,
      max_steps=FLAGS.max_steps,
      jpeg_quality=FLAGS.jpeg_quality,
      upscale=FLAGS.upscale,
      online_rl=FLAGS.online_rl,
      rl_batch_episodes=FLAGS.rl_batch_episodes,
      rl_checkpoint_path=FLAGS.rl_checkpoint_path,
      history_out=FLAGS.history_out,
      rl_kl_beta=FLAGS.rl_kl_beta,
      rl_gate_enabled=FLAGS.rl_gate_enabled,
  )

  def _shutdown(_signum: int, _frame: Any) -> None:
    threading.Thread(target=server.shutdown, daemon=True).start()

  signal.signal(signal.SIGTERM, _shutdown)
  signal.signal(signal.SIGINT, _shutdown)

  runner.start()
  logging.info(
      "Local 12 FPS PPO stream listening on http://%s:%d (online_rl=%s, levels=%s)",
      FLAGS.host,
      server.server_port,
      FLAGS.online_rl,
      levels,
  )
  try:
    server.serve_forever()
  finally:
    runner.stop()
    server.server_close()


if __name__ == "__main__":
  app.run(main)
