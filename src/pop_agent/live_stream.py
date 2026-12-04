"""Zero-dependency live web stream server for Raspberry Pi Prince of Persia.

Polls the Raspberry Pi bridge at a bounded rate (default 2.0 FPS) ONLY while at
least one browser viewer is connected, caches the latest frame and game state in
memory, and fans them out to any number of LAN or Tailscale browser clients via
MJPEG and JSON endpoints.
"""

from collections import deque
from collections.abc import Callable
from functools import partial
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import io
import json
import signal
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from absl import app
from absl import flags
from absl import logging
from PIL import Image

FLAGS = flags.FLAGS

flags.DEFINE_string("host", "0.0.0.0", "Host address to bind the server to.")
flags.DEFINE_integer("port", 8088, "Port to listen on for HTTP requests.")
flags.DEFINE_string(
    "pi_url",
    "http://192.168.86.57:8765",
    "Base HTTP URL of the Raspberry Pi bridge.",
)
flags.DEFINE_float(
    "fps",
    2.0,
    "Maximum Raspberry Pi polling rate in frames per second.",
)
flags.DEFINE_integer(
    "jpeg_quality",
    82,
    "JPEG encoding quality (1-95) for /stream.mjpg and /frame.jpg.",
)
flags.DEFINE_float(
    "request_timeout_s",
    4.0,
    "HTTP timeout in seconds when polling the Raspberry Pi bridge.",
)

_VIEWER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Prince of Persia — Live Pi Stream</title>
  <style>
    :root {
      --bg: #0b0e14;
      --panel: #131924;
      --border: #232d3f;
      --text: #e6edf3;
      --muted: #8b949e;
      --ok: #3fb950;
      --warn: #d29922;
      --bad: #f85149;
      --accent: #58a6ff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 16px;
      gap: 12px;
    }
    .shell {
      width: min(960px, 100%);
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
    }
    .topbar, .telemetry {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px 16px;
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      font-size: 13px;
    }
    .telemetry {
      border-bottom: none;
      border-top: 1px solid var(--border);
      justify-content: flex-start;
    }
    .title { font-weight: 700; letter-spacing: 0.03em; }
    .status { display: inline-flex; align-items: center; gap: 8px; }
    .dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: var(--warn);
      display: inline-block;
    }
    .dot.live { background: var(--ok); }
    .dot.offline { background: var(--bad); }
    .stage {
      background: #000;
      display: flex;
      align-items: center;
      justify-content: center;
      aspect-ratio: 16 / 10;
      width: 100%;
    }
    .stage img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      image-rendering: pixelated;
      image-rendering: crisp-edges;
      display: block;
    }
    .stat {
      background: #0d121b;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 10px;
    }
    .stat b { color: var(--accent); font-weight: 600; }
  </style>
</head>
<body>
  <div class="shell">
    <div class="topbar">
      <div class="title">PRINCE OF PERSIA // PI LIVE</div>
      <div class="status">
        <span id="dot" class="dot"></span>
        <span id="conn">CONNECTING</span>
      </div>
    </div>
    <div class="stage">
      <img id="stream" src="/stream.mjpg" alt="Live Raspberry Pi gameplay">
    </div>
    <div class="telemetry">
      <div class="stat">Level: <b id="level">-</b></div>
      <div class="stat">Room: <b id="room">-</b></div>
      <div class="stat">HP: <b id="hp">-</b></div>
      <div class="stat">Sword: <b id="sword">-</b></div>
      <div class="stat">Guard HP: <b id="guard">-</b></div>
      <div class="stat">FPS: <b id="fps">0.0</b></div>
      <div class="stat">Viewers: <b id="viewers">0</b></div>
    </div>
  </div>
  <script>
    const img = document.getElementById("stream");
    const dot = document.getElementById("dot");
    const conn = document.getElementById("conn");
    img.addEventListener("error", () => {
      setTimeout(() => { img.src = "/stream.mjpg?t=" + Date.now(); }, 1500);
    });
    async function pollState() {
      try {
        const res = await fetch("/api/state", { cache: "no-store" });
        const s = await res.json();
        const isLive = Boolean(s.connected);
        dot.className = "dot " + (isLive ? "live" : "offline");
        conn.textContent = isLive ? "LIVE" : (s.last_error || "OFFLINE");
        document.getElementById("level").textContent = s.level ?? "-";
        document.getElementById("room").textContent = s.drawn_room ?? "-";
        const hpCurr = s.hitp_curr ?? "-";
        const hpMax = s.hitp_max ?? "-";
        document.getElementById("hp").textContent = hpCurr + "/" + hpMax;
        document.getElementById("sword").textContent = s.have_sword ? "YES" : "NO";
        const guardAlive = s.guard && s.guard.alive;
        document.getElementById("guard").textContent =
          guardAlive ? (s.guardhp_curr ?? s.guard.hp ?? "-") : "--";
        document.getElementById("fps").textContent =
          typeof s.stream_fps === "number" ? s.stream_fps.toFixed(1) : "0.0";
        document.getElementById("viewers").textContent = s.viewers ?? 0;
      } catch (_err) {
        dot.className = "dot offline";
        conn.textContent = "DISCONNECTED";
      }
    }
    pollState();
    setInterval(pollState, 500);
  </script>
</body>
</html>
"""


def _encode_image_bytes(
    raw_bytes: bytes,
    image_format: str,
    jpeg_quality: int = 82,
) -> bytes:
  """Converts raw image bytes (PPM, PNG, JPEG) to the requested format."""
  with Image.open(io.BytesIO(raw_bytes)) as img:
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    if image_format == "JPEG":
      rgb.save(buf, format="JPEG", quality=jpeg_quality)
    else:
      rgb.save(buf, format="PNG")
    return buf.getvalue()


def _http_get_bytes(url: str, timeout_s: float) -> bytes:
  """Fetches raw bytes from an HTTP endpoint."""
  req = urllib.request.Request(url=url, method="GET")
  try:
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
      return resp.read()
  except urllib.error.URLError as exc:
    raise RuntimeError(f"GET {url} failed: {exc}") from exc


class PiFrameBroker:
  """Viewer-gated Raspberry Pi poller and shared frame/state cache."""

  def __init__(
      self,
      pi_url: str = "http://192.168.86.57:8765",
      fps: float = 2.0,
      jpeg_quality: int = 82,
      request_timeout_s: float = 4.0,
      fetcher: Callable[[str, float], bytes] = _http_get_bytes,
  ) -> None:
    """Initializes the shared broker and starts its idle background poller.

    Args:
      pi_url: Base URL of the Raspberry Pi bridge.
      fps: Maximum polling rate in frames per second.
      jpeg_quality: JPEG encoding quality (1-95).
      request_timeout_s: Timeout in seconds for each Pi HTTP request.
      fetcher: Callable taking ``(url, timeout_s)`` and returning raw bytes.
    """
    self._pi_url = pi_url.rstrip("/")
    self._min_interval_s = 1.0 / max(fps, 0.1)
    self._target_fps = max(fps, 0.1)
    self._jpeg_quality = max(1, min(95, jpeg_quality))
    self._request_timeout_s = request_timeout_s
    self._fetcher = fetcher

    self._cond = threading.Condition()
    self._fetch_lock = threading.Lock()
    self._stop = False
    self._viewers = 0
    self._frame_seq = 0
    self._jpeg_bytes: bytes | None = None
    self._png_bytes: bytes | None = None
    self._raw_frame_bytes: bytes | None = None
    self._state: dict[str, Any] = {}
    self._connected = False
    self._last_error: str | None = None
    self._last_fetch_monotonic = 0.0
    self._frame_times: deque[float] = deque(maxlen=10)

    self._thread = threading.Thread(
        target=self._poll_loop,
        name="pi-poller",
        daemon=True,
    )
    self._thread.start()

  @property
  def pi_url(self) -> str:
    """Returns the normalized Pi bridge base URL."""
    return self._pi_url

  @property
  def target_fps(self) -> float:
    """Returns the configured maximum polling FPS."""
    return self._target_fps

  def stop(self) -> None:
    """Stops the background poller thread and wakes any waiting viewers."""
    with self._cond:
      self._stop = True
      self._cond.notify_all()
    self._thread.join(timeout=2.0)

  def add_viewer(self) -> int:
    """Registers an active stream viewer and wakes the Pi poller."""
    with self._cond:
      self._viewers += 1
      count = self._viewers
      self._cond.notify_all()
      return count

  def remove_viewer(self) -> int:
    """Unregisters an active stream viewer."""
    with self._cond:
      self._viewers = max(0, self._viewers - 1)
      return self._viewers

  def _measured_fps_locked(self) -> float:
    """Computes recent frame delivery FPS while holding ``self._cond``."""
    if len(self._frame_times) < 2:
      return 0.0
    span = self._frame_times[-1] - self._frame_times[0]
    if span <= 0.0:
      return 0.0
    return (len(self._frame_times) - 1) / span

  def health_payload(self) -> dict[str, Any]:
    """Returns health and viewer summary JSON."""
    with self._cond:
      return {
          "ok": True,
          "viewers": self._viewers,
          "fps": round(self._measured_fps_locked(), 2),
          "target_fps": self._target_fps,
          "connected": self._connected,
          "frame_seq": self._frame_seq,
          "pi_url": self._pi_url,
      }

  def _poll_once(self) -> None:
    """Fetches state and frame from the Pi bridge respecting ``min_interval_s``."""
    with self._fetch_lock:
      now = time.monotonic()
      if (
          self._last_fetch_monotonic > 0.0
          and now - self._last_fetch_monotonic < self._min_interval_s * 0.9
      ):
        return
      self._last_fetch_monotonic = now

      try:
        state_raw = self._fetcher(
            f"{self._pi_url}/state", self._request_timeout_s
        )
        state = json.loads(state_raw.decode("utf-8"))
        if not isinstance(state, dict):
          raise ValueError("Pi /state did not return a JSON object")
        frame_raw = self._fetcher(
            f"{self._pi_url}/frame", self._request_timeout_s
        )
        jpeg_bytes = _encode_image_bytes(
            frame_raw, "JPEG", jpeg_quality=self._jpeg_quality
        )
      except Exception as exc:
        with self._cond:
          self._connected = False
          self._last_error = str(exc)
        logging.warning("Pi poll failed: %s", exc)
        return

      done_at = time.monotonic()
      with self._cond:
        self._state = state
        self._raw_frame_bytes = frame_raw
        self._jpeg_bytes = jpeg_bytes
        self._png_bytes = None
        self._frame_seq += 1
        self._connected = True
        self._last_error = None
        self._frame_times.append(done_at)
        self._cond.notify_all()

  def _poll_loop(self) -> None:
    """Polls the Pi only while at least one viewer is connected."""
    while True:
      with self._cond:
        while not self._stop and self._viewers == 0:
          self._cond.wait()
        if self._stop:
          return

      cycle_start = time.monotonic()
      self._poll_once()
      elapsed = time.monotonic() - cycle_start
      sleep_s = max(0.0, self._min_interval_s - elapsed)
      if sleep_s > 0.0:
        with self._cond:
          if self._stop:
            return
          self._cond.wait(timeout=sleep_s)

  def get_state(self) -> dict[str, Any]:
    """Returns latest cached Pi state merged with stream telemetry."""
    with self._cond:
      has_state = bool(self._state) or self._connected
    if not has_state:
      self._poll_once()
    with self._cond:
      payload = dict(self._state)
      payload.update({
          "connected": self._connected,
          "viewers": self._viewers,
          "stream_fps": round(self._measured_fps_locked(), 2),
          "target_fps": self._target_fps,
          "frame_seq": self._frame_seq,
          "last_error": self._last_error,
      })
      return payload

  def get_frame_bytes(self, image_format: str = "JPEG") -> bytes | None:
    """Returns cached JPEG or PNG frame bytes, polling once if cache is empty."""
    with self._cond:
      empty = self._raw_frame_bytes is None
    if empty:
      self._poll_once()
    with self._cond:
      if image_format == "JPEG":
        return self._jpeg_bytes
      if self._png_bytes is None and self._raw_frame_bytes is not None:
        self._png_bytes = _encode_image_bytes(self._raw_frame_bytes, "PNG")
      return self._png_bytes

  def wait_for_frame(
      self, last_seq: int, timeout_s: float = 2.0
  ) -> tuple[int, bytes | None, bool]:
    """Waits for a newer JPEG frame than ``last_seq``."""
    with self._cond:
      if not self._stop and self._frame_seq <= last_seq:
        self._cond.wait(timeout=timeout_s)
      return self._frame_seq, self._jpeg_bytes, self._stop


class LiveStreamHandler(BaseHTTPRequestHandler):
  """HTTP request handler for the live stream viewer and endpoints."""

  protocol_version = "HTTP/1.1"

  def __init__(
      self,
      *args: Any,
      broker: PiFrameBroker,
      **kwargs: Any,
  ) -> None:
    self._broker = broker
    super().__init__(*args, **kwargs)

  def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
    logging.debug("HTTP %s - %s", self.client_address[0], format % args)

  def _send_bytes(
      self, status: int, content_type: str, body: bytes, no_cache: bool = True
  ) -> None:
    self.send_response(status)
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(body)))
    if no_cache:
      self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
    self.end_headers()
    self.wfile.write(body)

  def _send_json(self, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    self._send_bytes(status, "application/json", body)

  def _stream_mjpg(self) -> None:
    self.close_connection = True
    self.send_response(200)
    self.send_header(
        "Content-Type", "multipart/x-mixed-replace; boundary=frame"
    )
    self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
    self.send_header("Connection", "close")
    self.end_headers()

    self._broker.add_viewer()
    last_seq = 0
    try:
      while True:
        seq, jpeg_bytes, stopped = self._broker.wait_for_frame(
            last_seq, timeout_s=2.0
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
    elif path == "/health":
      self._send_json(200, self._broker.health_payload())
    elif path == "/api/state":
      self._send_json(200, self._broker.get_state())
    elif path in ("/frame.jpg", "/frame.png"):
      fmt = "JPEG" if path.endswith(".jpg") else "PNG"
      ctype = "image/jpeg" if fmt == "JPEG" else "image/png"
      data = self._broker.get_frame_bytes(fmt)
      if data is None:
        self._send_json(503, {"ok": False, "error": "frame unavailable"})
      else:
        self._send_bytes(200, ctype, data)
    elif path == "/stream.mjpg":
      self._stream_mjpg()
    else:
      self._send_json(404, {"ok": False, "error": "not found"})


class LiveStreamServer(ThreadingHTTPServer):
  """Threaded HTTP server with address reuse and daemon worker threads."""

  allow_reuse_address = True
  daemon_threads = True


def create_server(
    host: str,
    port: int,
    pi_url: str = "http://192.168.86.57:8765",
    fps: float = 2.0,
    jpeg_quality: int = 82,
    request_timeout_s: float = 4.0,
) -> tuple[LiveStreamServer, PiFrameBroker]:
  """Creates a configured ``LiveStreamServer`` and its ``PiFrameBroker``."""
  broker = PiFrameBroker(
      pi_url=pi_url,
      fps=fps,
      jpeg_quality=jpeg_quality,
      request_timeout_s=request_timeout_s,
  )
  handler_cls = partial(LiveStreamHandler, broker=broker)
  server = LiveStreamServer((host, port), handler_cls)
  return server, broker


def main(argv: list[str]) -> None:
  """Starts the live stream HTTP server until interrupted."""
  del argv
  server, broker = create_server(
      host=FLAGS.host,
      port=FLAGS.port,
      pi_url=FLAGS.pi_url,
      fps=FLAGS.fps,
      jpeg_quality=FLAGS.jpeg_quality,
      request_timeout_s=FLAGS.request_timeout_s,
  )

  def _shutdown(_signum: int, _frame: Any) -> None:
    threading.Thread(target=server.shutdown, daemon=True).start()

  signal.signal(signal.SIGTERM, _shutdown)
  signal.signal(signal.SIGINT, _shutdown)

  logging.info(
      "Live stream server listening on http://%s:%d (pi=%s, max_fps=%.2f)",
      FLAGS.host,
      server.server_port,
      FLAGS.pi_url,
      FLAGS.fps,
  )
  try:
    server.serve_forever()
  finally:
    broker.stop()
    server.server_close()


if __name__ == "__main__":
  app.run(main)
