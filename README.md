# pop-gemini-agent

Autonomous closed-loop agent playing 1989 *Prince of Persia* (SDLPoP) live on a Raspberry Pi over HTTP using `gemini-decision-1` (`0` output tokens), a deterministic 30-tile intra-room Dijkstra planner, and a blank-slate fog-of-war room graph—with zero cheats, zero level spoilers, and zero pixel vision.

Deep-dive write-up: [How Antigravity Solved 1989 Prince of Persia](https://theshybulb.com/2026/11/30/how-antigravity-solved-1989-prince-of-persia.html)

---

## Verified Results

| Level | Clear Rate | Deaths | Steps | API Calls (`gemini-decision-1`) | Guards Defeated | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Level 1** | `3-of-3` | `0` | — | `7–18` | — | Blank-slate discovery + persistent map tests |
| **Level 2** | `2-of-2` | `0` | `69–77` | `6–7` | `5` | Multi-guard combat, switches, ledge drops, exit door |

Key design shift: earlier attempts asked an LLM to emit low-level motor inputs per frame, which failed on timing-critical platforming and multi-room backtracking. Splitting **what room-level goal to pursue** (`gemini-decision-1` categorical choice over legal options) from **how to traverse a 30-tile (`3x10`) room** (deterministic Dijkstra + Pi-side skill primitives) dropped API calls per level clear into single digits.

---

## Architecture

```text
  [ SDLPoP on Raspberry Pi ]
     ▲  /dev/uinput (keys, macros, closed-loop skills)
     │  /proc/<pid>/mem (30-tile grid, kid, guard, gates) + Dispmanx /frame
     ▼
  [ pi_bridge/pi_bridge.py :8765 ]
     ▲  HTTP JSON + PPM frames
     ▼
  [ src/pop_agent/simple_agent.py ]
     ├── SimpleFogMap         (self-learned room graph from live /state only)
     ├── 30-tile Dijkstra     (legal room goals + next (skill, kwargs) step)
     ├── gemini-decision-1    (0-output-token choice across 2–5 legal goals)
     └── BackgroundFrameRecorder (src/pop_agent/recorder.py -> HUD .webm)
```

### Repository Layout

- `src/pop_agent/simple_agent.py` — Active 299-line closed-loop agent (`SimpleFogMap`, 30-tile Dijkstra planner, `gemini-decision-1` policy, and Abseil CLI).
- `src/pop_agent/recorder.py` — Background HTTP frame polling and `ffmpeg` `.webm` renderer with goal HUD overlays.
- `src/pop_agent/pi_client.py` — HTTP client for the Raspberry Pi bridge (`/health`, `/state`, `/frame`, `/events`, `/macro`, `/skill`).
- `pi_bridge/pi_bridge.py` & `pi_bridge/pi_snap.c` — Raspberry Pi RetroPie bridge exposing SDLPoP RAM telemetry, Dispmanx screenshots, and `/dev/uinput` motor primitives.
- **Earlier iterations (preserved for reference):** `src/pop_agent/decisions_policy.py`, `src/pop_agent/strategist.py`, `src/pop_agent/world_map.py`, `src/pop_agent/room_navigator.py` (`RoomNavigator`), `src/pop_agent/room_goals_policy.py`, and `src/pop_agent/cli.py`.
- `tests/` — Deterministic unit tests covering fog-of-war mapping, room navigation, bridge client, and agent loop (`184` tests, no live Pi or API calls required).
- `DISTILLED_CLASSIFIER_PLAN.md` — Follow-up design note for distilling `gemini-decision-1` traces into an offline `<50 KB` local scorer.

---

## Clean-Room Quickstart (<60s)

```bash
git clone https://github.com/MahadevanSrinivasan/pop-gemini-agent.git
cd pop-gemini-agent
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
PYTHONPATH=src .venv/bin/python3 -m pytest -q
```

Expected test output:

```text
184 passed
```

---

## Live Gameplay Usage

### 1. Start the Bridge on the Raspberry Pi

Compile `pi_snap.c` against VideoCore Dispmanx headers on the Pi and launch `pi_bridge.py` alongside a running SDLPoP instance:

```bash
gcc -O2 -I/opt/vc/include -L/opt/vc/lib -lbcm_host pi_bridge/pi_snap.c -o /home/pi/pop_bridge/pi_snap
python3 pi_bridge/pi_bridge.py
```

Verify connectivity from your controller machine:

```bash
curl -s http://<pi-ip>:8765/health
```

### 2. Configure `GEMINI_API_KEY`

Export your Gemini API key (or place it in a local `.env` file, which is ignored by `.gitignore`):

```bash
export GEMINI_API_KEY="your-api-key"
```

### 3. Run `simple_agent.py`

```bash
PYTHONPATH=src .venv/bin/python3 -m pop_agent.simple_agent \
  --bridge_url=http://<pi-ip>:8765 \
  --model=gemini-decision-1 \
  --memory_path=pop_memory.json \
  --video_out=run.webm \
  --max_turns=180
```

Useful flags:
- `--bridge_url`: Base HTTP URL of `pi_bridge.py` (e.g., `http://<pi-ip>:8765` or `http://127.0.0.1:8765` over an SSH tunnel).
- `--memory_path`: Optional JSON path to persist static room topology across episodes (dynamic gates, buttons, swords, and guards reset per attempt).
- `--video_out`: Optional `.webm` output path (requires `ffmpeg` on `$PATH`).
- `--map_out`: Optional JSON dump of the discovered `SimpleFogMap` at episode end.
- `--max_turns` / `--max_steps`: Episode budget (`--max_steps > 0` overrides `--max_turns`).

---

## License

MIT License — see [LICENSE](LICENSE).
