"""Offline unit tests for pop_agent.pi_client using absltest and parameterized."""

import io
import json
from pathlib import Path
import tempfile
from unittest import mock
import urllib.error

from absl.testing import absltest
from absl.testing import parameterized
from PIL import Image

from pop_agent.pi_client import PiBridgeClient
from pop_agent.pi_client import PiBridgeError


def _make_ppm_bytes(width: int = 8, height: int = 6) -> bytes:
  """Builds a valid binary P6 PPM image in memory."""
  image = Image.new("RGB", (width, height), color=(12, 34, 56))
  buf = io.BytesIO()
  image.save(buf, format="PPM")
  return buf.getvalue()


def _mock_response(body: bytes) -> mock.MagicMock:
  """Creates a context-manager mock compatible with urllib.request.urlopen."""
  resp = mock.MagicMock()
  resp.read.return_value = body
  resp.__enter__.return_value = resp
  resp.__exit__.return_value = False
  return resp


class PiBridgeClientTest(parameterized.TestCase):
  """Tests for PiBridgeClient with mocked HTTP transport."""

  def setUp(self) -> None:
    super().setUp()
    self.client = PiBridgeClient(base_url="http://pi.local:8765/", timeout_s=5.0)

  def test_base_url_strips_trailing_slash(self) -> None:
    self.assertEqual(self.client.base_url, "http://pi.local:8765")

  @mock.patch("urllib.request.urlopen")
  def test_health_success(self, mock_urlopen: mock.MagicMock) -> None:
    mock_urlopen.return_value = _mock_response(b'{"ok": true}')
    result = self.client.health()
    self.assertEqual(result, {"ok": True})
    request = mock_urlopen.call_args.args[0]
    self.assertEqual(request.full_url, "http://pi.local:8765/health")
    self.assertEqual(request.get_method(), "GET")

  @mock.patch("urllib.request.urlopen")
  def test_capture_frame_converts_ppm_to_png(self, mock_urlopen: mock.MagicMock) -> None:
    ppm_bytes = _make_ppm_bytes(width=16, height=12)
    mock_urlopen.return_value = _mock_response(ppm_bytes)

    with tempfile.TemporaryDirectory() as tmpdir:
      out_path = Path(tmpdir) / "nested" / "frame.png"
      saved_path = self.client.capture_frame(out_path)
      self.assertEqual(saved_path, out_path)
      self.assertTrue(out_path.exists())
      with Image.open(out_path) as saved_img:
        self.assertEqual(saved_img.format, "PNG")
        self.assertEqual(saved_img.size, (16, 12))
        self.assertEqual(saved_img.mode, "RGB")

  @mock.patch("urllib.request.urlopen")
  def test_send_events_posts_expected_payload(self, mock_urlopen: mock.MagicMock) -> None:
    mock_urlopen.return_value = _mock_response(b'{"ok": true, "events_executed": 3}')
    events = [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.25},
        {"key": "RIGHT", "down": False},
    ]
    result = self.client.send_events(events)
    self.assertEqual(result, {"ok": True, "events_executed": 3})

    request = mock_urlopen.call_args.args[0]
    self.assertEqual(request.full_url, "http://pi.local:8765/events")
    self.assertEqual(request.get_method(), "POST")
    self.assertEqual(request.headers["Content-type"], "application/json")
    self.assertEqual(json.loads(request.data.decode("utf-8")), {"events": events})

  @parameterized.named_parameters(
      dict(testcase_name="step_right", macro_name="step_right"),
      dict(testcase_name="run_jump_left", macro_name="run_jump_left"),
      dict(testcase_name="parry_strike", macro_name="parry_strike"),
  )
  @mock.patch("urllib.request.urlopen")
  def test_send_macro_posts_macro_name(
      self,
      mock_urlopen: mock.MagicMock,
      macro_name: str,
  ) -> None:
    mock_urlopen.return_value = _mock_response(b'{"ok": true}')
    result = self.client.send_macro(macro_name)
    self.assertEqual(result, {"ok": True})

    request = mock_urlopen.call_args.args[0]
    self.assertEqual(request.full_url, "http://pi.local:8765/macro")
    self.assertEqual(request.get_method(), "POST")
    self.assertEqual(
        json.loads(request.data.decode("utf-8")),
        {"name": macro_name},
    )

  def test_send_macro_rejects_empty_name(self) -> None:
    with self.assertRaises(ValueError):
      self.client.send_macro("   ")

  @mock.patch("urllib.request.urlopen")
  def test_bridge_ok_false_raises_error(self, mock_urlopen: mock.MagicMock) -> None:
    mock_urlopen.return_value = _mock_response(
        b'{"ok": false, "error": "unknown macro: bad"}'
    )
    with self.assertRaisesRegex(PiBridgeError, "unknown macro: bad"):
      self.client.send_macro("bad")

  @mock.patch("urllib.request.urlopen")
  def test_http_error_raises_pi_bridge_error(self, mock_urlopen: mock.MagicMock) -> None:
    err = urllib.error.HTTPError(
        url="http://pi.local:8765/frame",
        code=500,
        msg="Internal Server Error",
        hdrs=None,
        fp=io.BytesIO(b"snapshot failed"),
    )
    mock_urlopen.side_effect = err
    with self.assertRaisesRegex(PiBridgeError, "HTTP 500"):
      self.client.capture_frame("/tmp/ignored.png")

  @mock.patch("urllib.request.urlopen")
  def test_get_state_parses_gates_and_below_top_row(
      self, mock_urlopen: mock.MagicMock
  ) -> None:
    payload = {
        "ok": True,
        "level": 2,
        "drawn_room": 22,
        "kid": {"col": 1, "row": 2},
        "below_top_row": "W........W",
        "gates": [
            {
                "col": 4,
                "row": 1,
                "tile_id": 4,
                "type": "gate",
                "bg": 1,
                "is_open": True,
            }
        ],
    }
    mock_urlopen.return_value = _mock_response(json.dumps(payload).encode("utf-8"))
    result = self.client.get_state()
    self.assertEqual(result["below_top_row"], "W........W")
    self.assertTrue(result["gates"][0]["is_open"])

    request = mock_urlopen.call_args.args[0]
    self.assertEqual(request.full_url, "http://pi.local:8765/state")
    self.assertEqual(request.get_method(), "GET")

  @parameterized.named_parameters(
      dict(
          testcase_name="walk_to",
          skill_name="walk_to",
          kwargs={"col": 4},
      ),
      dict(
          testcase_name="step_to_edge",
          skill_name="step_to_edge",
          kwargs={"dir": "R"},
      ),
      dict(
          testcase_name="climb_ledge",
          skill_name="climb_ledge",
          kwargs={"dir": "L"},
      ),
      dict(
          testcase_name="safe_hang_drop",
          skill_name="safe_hang_drop",
          kwargs={"dir": "R"},
      ),
      dict(
          testcase_name="running_jump",
          skill_name="running_jump",
          kwargs={"dir": "R"},
      ),
      dict(
          testcase_name="fight_guard",
          skill_name="fight_guard",
          kwargs={"max_sec": 6.0},
      ),
  )
  @mock.patch("urllib.request.urlopen")
  def test_send_skill_posts_expected_payload(
      self,
      mock_urlopen: mock.MagicMock,
      skill_name: str,
      kwargs: dict[str, object],
  ) -> None:
    mock_urlopen.return_value = _mock_response(
        b'{"ok": true, "status": "ok", "reason": "done"}'
    )
    result = self.client.send_skill(skill_name, **kwargs)
    self.assertEqual(result["status"], "ok")

    request = mock_urlopen.call_args.args[0]
    self.assertEqual(request.full_url, "http://pi.local:8765/skill")
    self.assertEqual(request.get_method(), "POST")
    self.assertEqual(
        json.loads(request.data.decode("utf-8")),
        {"skill": skill_name, **kwargs},
    )

  def test_send_skill_rejects_empty_name(self) -> None:
    with self.assertRaises(ValueError):
      self.client.send_skill("  ")


if __name__ == "__main__":
  absltest.main()
