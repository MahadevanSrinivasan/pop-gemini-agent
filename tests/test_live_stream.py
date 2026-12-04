"""Unit tests for pop_agent.live_stream using a mocked Pi HTTP server."""

from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import io
import json
import threading
import time
from typing import Any
import urllib.request

from absl.testing import absltest
from PIL import Image

from pop_agent.live_stream import create_server


def _make_ppm_bytes(width: int = 32, height: int = 20) -> bytes:
  """Creates a valid binary PPM image simulating pi_bridge /frame."""
  img = Image.new("RGB", (width, height), color=(180, 90, 40))
  buf = io.BytesIO()
  img.save(buf, format="PPM")
  return buf.getvalue()


class _MockPiState:
  """Thread-safe counters and configurable responses for the mocked Pi server."""

  def __init__(self) -> None:
    self.lock = threading.Lock()
    self.frame_requests = 0
    self.state_requests = 0
    self.fail_requests = False
    self.frame_bytes = _make_ppm_bytes()
    self.state_payload: dict[str, Any] = {
        "ok": True,
        "level": 2,
        "drawn_room": 7,
        "have_sword": 1,
        "hitp_curr": 3,
        "hitp_max": 4,
        "guardhp_curr": 5,
        "guard": {"alive": 1, "hp": 5, "room": 7},
    }


class _MockPiHandler(BaseHTTPRequestHandler):
  """Minimal HTTP handler mimicking pi_bridge /state and /frame."""

  state: _MockPiState

  def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
    del format, args

  def do_GET(self) -> None:
    with self.state.lock:
      if self.path == "/state":
        self.state.state_requests += 1
      elif self.path == "/frame":
        self.state.frame_requests += 1
      should_fail = self.state.fail_requests
      payload = dict(self.state.state_payload)
      frame_bytes = self.state.frame_bytes

    if should_fail:
      self.send_response(500)
      self.end_headers()
      self.wfile.write(b'{"ok": false, "error": "mock error"}')
      return

    if self.path == "/state":
      body = json.dumps(payload).encode("utf-8")
      self.send_response(200)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)
    elif self.path == "/frame":
      self.send_response(200)
      self.send_header("Content-Type", "image/x-portable-pixmap")
      self.send_header("Content-Length", str(len(frame_bytes)))
      self.end_headers()
      self.wfile.write(frame_bytes)
    else:
      self.send_response(404)
      self.end_headers()


class _MockPiServer(ThreadingHTTPServer):
  allow_reuse_address = True
  daemon_threads = True


class LiveStreamServerTest(absltest.TestCase):
  """Tests for LiveStreamServer, PiFrameBroker, and HTTP endpoints."""

  def setUp(self) -> None:
    super().setUp()
    self.pi_state = _MockPiState()

    class BoundHandler(_MockPiHandler):
      state = self.pi_state

    self.pi_server = _MockPiServer(("127.0.0.1", 0), BoundHandler)
    self.pi_thread = threading.Thread(
        target=self.pi_server.serve_forever, daemon=True
    )
    self.pi_thread.start()
    pi_url = f"http://127.0.0.1:{self.pi_server.server_port}"

    self.stream_server, self.broker = create_server(
        host="127.0.0.1",
        port=0,
        pi_url=pi_url,
        fps=4.0,
        jpeg_quality=82,
        request_timeout_s=2.0,
    )
    self.stream_thread = threading.Thread(
        target=self.stream_server.serve_forever, daemon=True
    )
    self.stream_thread.start()
    self.base_url = f"http://127.0.0.1:{self.stream_server.server_port}"

  def tearDown(self) -> None:
    self.broker.stop()
    self.stream_server.shutdown()
    self.stream_server.server_close()
    self.pi_server.shutdown()
    self.pi_server.server_close()
    super().tearDown()

  def _get_json(self, path: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{self.base_url}{path}", timeout=3.0) as resp:
      self.assertEqual(resp.status, 200)
      return json.loads(resp.read().decode("utf-8"))

  def test_idle_server_performs_zero_pi_fetches(self) -> None:
    with urllib.request.urlopen(f"{self.base_url}/", timeout=3.0) as resp:
      self.assertEqual(resp.status, 200)
      html = resp.read().decode("utf-8")
      self.assertIn("/stream.mjpg", html)
      self.assertIn("/api/state", html)

    health = self._get_json("/health")
    self.assertTrue(health["ok"])
    self.assertEqual(health["viewers"], 0)

    time.sleep(0.35)
    with self.pi_state.lock:
      self.assertEqual(self.pi_state.frame_requests, 0)
      self.assertEqual(self.pi_state.state_requests, 0)

  def test_api_state_and_frame_endpoints(self) -> None:
    state = self._get_json("/api/state")
    self.assertTrue(state["connected"])
    self.assertEqual(state["level"], 2)
    self.assertEqual(state["drawn_room"], 7)
    self.assertEqual(state["hitp_curr"], 3)
    self.assertEqual(state["hitp_max"], 4)
    self.assertEqual(state["have_sword"], 1)
    self.assertEqual(state["guardhp_curr"], 5)

    with urllib.request.urlopen(
        f"{self.base_url}/frame.jpg", timeout=3.0
    ) as resp:
      self.assertEqual(resp.status, 200)
      self.assertEqual(resp.headers.get_content_type(), "image/jpeg")
      with Image.open(io.BytesIO(resp.read())) as img:
        self.assertEqual(img.format, "JPEG")
        self.assertEqual(img.size, (32, 20))

    with urllib.request.urlopen(
        f"{self.base_url}/frame.png", timeout=3.0
    ) as resp:
      self.assertEqual(resp.status, 200)
      self.assertEqual(resp.headers.get_content_type(), "image/png")
      with Image.open(io.BytesIO(resp.read())) as img:
        self.assertEqual(img.format, "PNG")
        self.assertEqual(img.size, (32, 20))

  def test_mjpeg_stream_gates_pi_polling(self) -> None:
    with urllib.request.urlopen(
        f"{self.base_url}/stream.mjpg", timeout=4.0
    ) as resp:
      self.assertEqual(resp.status, 200)
      self.assertIn("multipart/x-mixed-replace", resp.headers["Content-Type"])

      # Read until we observe at least one complete JPEG frame boundary.
      buffer = b""
      deadline = time.monotonic() + 3.0
      while time.monotonic() < deadline:
        chunk = resp.read(512)
        if not chunk:
          break
        buffer += chunk
        if b"--frame\r\n" in buffer and b"\xff\xd8" in buffer and b"\xff\xd9" in buffer:
          break

      self.assertIn(b"--frame\r\n", buffer)
      self.assertIn(b"Content-Type: image/jpeg", buffer)
      health = self._get_json("/health")
      self.assertEqual(health["viewers"], 1)
      self.assertTrue(health["connected"])

    # Wait briefly for the server handler to register the closed socket.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
      if self._get_json("/health")["viewers"] == 0:
        break
      time.sleep(0.05)
    self.assertEqual(self._get_json("/health")["viewers"], 0)

    # Confirm polling stops once 0 viewers remain.
    time.sleep(0.1)
    with self.pi_state.lock:
      count_after_disconnect = self.pi_state.frame_requests
    time.sleep(0.4)
    with self.pi_state.lock:
      self.assertEqual(self.pi_state.frame_requests, count_after_disconnect)

  def test_pi_error_sets_disconnected_state(self) -> None:
    with self.pi_state.lock:
      self.pi_state.fail_requests = True

    state = self._get_json("/api/state")
    self.assertFalse(state["connected"])
    self.assertIsNotNone(state["last_error"])

    health = self._get_json("/health")
    self.assertTrue(health["ok"])
    self.assertFalse(health["connected"])


if __name__ == "__main__":
  absltest.main()
