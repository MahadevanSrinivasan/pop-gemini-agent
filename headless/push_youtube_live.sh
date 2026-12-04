#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${REPO_ROOT}/.env"
STREAM_PORT="${STREAM_PORT:-8089}"
BROADCAST_URL="http://127.0.0.1:${STREAM_PORT}/broadcast.mjpg"
HEALTH_URL="http://127.0.0.1:${STREAM_PORT}/health"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

if [[ -z "${YOUTUBE_STREAM_KEY:-}" ]]; then
  echo "ERROR: YOUTUBE_STREAM_KEY is not set." >&2
  echo "Add YOUTUBE_STREAM_KEY=<your-youtube-stream-key> to ${ENV_FILE} or export it in your shell." >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: ffmpeg is not installed or not in PATH." >&2
  echo "Install it on Ubuntu/Debian with: sudo apt-get update && sudo apt-get install -y ffmpeg" >&2
  exit 1
fi

if command -v curl >/dev/null 2>&1; then
  if ! curl -sf "${HEALTH_URL}" >/dev/null; then
    echo "ERROR: Local broadcast server is not reachable at ${HEALTH_URL}." >&2
    echo "Start it first with: PYTHONPATH=src:. .venv/bin/python3 headless/local_live_stream.py --port=${STREAM_PORT}" >&2
    exit 1
  fi
fi

echo "Streaming 1280x720 PPO broadcast from ${BROADCAST_URL} to YouTube Live..."
exec ffmpeg -nostdin -hide_banner -loglevel warning -stats \
  -f mpjpeg -i "${BROADCAST_URL}" \
  -re -f lavfi -i anullsrc=channel_layout=stereo:sample_rate=44100 \
  -vf "setpts=(RTCTIME-RTCSTART)/(TB*1000000)" \
  -fps_mode cfr -r 30 \
  -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p \
  -b:v 2500k -maxrate 2500k -bufsize 5000k -g 60 \
  -c:a aac -b:a 128k -ar 44100 \
  -f flv "rtmp://a.rtmp.youtube.com/live2/${YOUTUBE_STREAM_KEY}"
