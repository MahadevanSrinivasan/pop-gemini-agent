"""HTTP client for the Raspberry Pi Dispmanx + uinput SDLPoP bridge."""

from collections.abc import Mapping, Sequence
import io
import json
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

from absl import logging
from PIL import Image


class PiBridgeError(RuntimeError):
  """Raised when the Pi bridge returns an error or invalid payload."""


class PiBridgeClient:
  """Client for capturing frames and sending keyboard events to the Pi bridge."""

  def __init__(
      self,
      base_url: str = "http://192.168.86.57:8765",
      timeout_s: float = 15.0,
  ) -> None:
    """Initializes the bridge client.

    Args:
      base_url: Base HTTP URL of the Pi bridge server.
      timeout_s: Socket timeout in seconds for HTTP requests.
    """
    self._base_url = base_url.rstrip("/")
    self._timeout_s = timeout_s

  @property
  def base_url(self) -> str:
    """Returns the normalized base URL."""
    return self._base_url

  def _request_bytes(
      self,
      path: str,
      payload: Mapping[str, Any] | None = None,
  ) -> bytes:
    """Executes a GET or JSON POST request and returns the raw response bytes.

    Args:
      path: Endpoint path beginning with '/'.
      payload: Optional JSON-serializable request body for POST requests.

    Returns:
      Raw HTTP response body bytes.

    Raises:
      PiBridgeError: If the HTTP request fails or cannot connect.
    """
    url = f"{self._base_url}{path}"
    data: bytes | None = None
    headers: dict[str, str] = {}
    method = "GET"
    if payload is not None:
      data = json.dumps(payload).encode("utf-8")
      headers["Content-Type"] = "application/json"
      method = "POST"

    request = urllib.request.Request(
        url=url,
        data=data,
        headers=headers,
        method=method,
    )
    try:
      with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
        return response.read()
    except urllib.error.HTTPError as exc:
      body = exc.read().decode("utf-8", errors="replace")
      raise PiBridgeError(
          f"HTTP {exc.code} from {url}: {body or exc.reason}"
      ) from exc
    except urllib.error.URLError as exc:
      raise PiBridgeError(f"Failed to reach {url}: {exc.reason}") from exc

  def _request_json(
      self,
      path: str,
      payload: Mapping[str, Any] | None = None,
  ) -> dict[str, Any]:
    """Executes an HTTP request and parses a JSON dictionary response.

    Args:
      path: Endpoint path beginning with '/'.
      payload: Optional JSON request body for POST requests.

    Returns:
      Parsed JSON response dictionary.

    Raises:
      PiBridgeError: If the response is not valid JSON or has ``ok: false``.
    """
    raw = self._request_bytes(path=path, payload=payload)
    try:
      parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
      raise PiBridgeError(f"Invalid JSON response from {path}: {exc}") from exc

    if not isinstance(parsed, dict):
      raise PiBridgeError(f"Expected JSON object from {path}, got {type(parsed)}")
    if parsed.get("ok") is False:
      error_msg = parsed.get("error", "unknown bridge error")
      raise PiBridgeError(f"Bridge error on {path}: {error_msg}")
    return parsed

  def health(self) -> dict[str, Any]:
    """Checks the health endpoint of the Pi bridge.

    Returns:
      Parsed JSON dictionary from ``GET /health``.
    """
    result = self._request_json("/health")
    logging.info("Pi bridge health OK: %s", result)
    return result

  def capture_frame(self, out_path: str | Path) -> Path:
    """Captures a live PPM frame from the Pi bridge and saves it as PNG.

    Args:
      out_path: Destination filesystem path for the output PNG image.

    Returns:
      Resolved Path to the saved PNG file.

    Raises:
      PiBridgeError: If fetching or decoding the frame image fails.
    """
    raw = self._request_bytes("/frame")
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
      with Image.open(io.BytesIO(raw)) as image:
        rgb_image = image.convert("RGB")
        rgb_image.save(destination, format="PNG")
    except Exception as exc:
      raise PiBridgeError(f"Failed to decode or save frame: {exc}") from exc

    logging.info("Captured live frame to %s (%d raw bytes)", destination, len(raw))
    return destination

  def send_events(self, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Sends a sequence of low-level keyboard/sleep events to ``POST /events``.

    Args:
      events: Sequence of event mappings, e.g. ``{"key": "RIGHT", "down": True}``
        or ``{"sleep": 0.4}``.

    Returns:
      Parsed JSON dictionary from ``POST /events``.
    """
    event_list = [dict(event) for event in events]
    result = self._request_json("/events", payload={"events": event_list})
    logging.info("Sent %d event(s): %s", len(event_list), result)
    return result

  def send_macro(self, name: str) -> dict[str, Any]:
    """Triggers a named input macro on ``POST /macro``.

    Args:
      name: Macro name supported by the Pi bridge (e.g. ``step_right``).

    Returns:
      Parsed JSON dictionary from ``POST /macro``.

    Raises:
      ValueError: If ``name`` is empty.
    """
    if not name.strip():
      raise ValueError("Macro name must be non-empty.")
    result = self._request_json("/macro", payload={"name": name})
    logging.info("Executed macro %r: %s", name, result)
    return result

  def get_state(self) -> dict[str, Any]:
    """Fetches the current SDLPoP memory-mapped room/character state.

    Returns:
      Parsed JSON dictionary from ``GET /state``.
    """
    result = self._request_json("/state")
    logging.info(
        "Fetched state: level=%s room=%s col=%s row=%s",
        result.get("level"),
        result.get("drawn_room"),
        result.get("kid", {}).get("col"),
        result.get("kid", {}).get("row"),
    )
    return result

  def send_skill(self, skill: str, **kwargs: Any) -> dict[str, Any]:
    """Executes a closed-loop motor skill primitive on ``POST /skill``.

    Args:
      skill: Skill name supported by the Pi bridge (e.g. ``walk_to``).
      **kwargs: Additional JSON parameters forwarded for the skill.

    Returns:
      Parsed JSON dictionary from ``POST /skill``.

    Raises:
      ValueError: If ``skill`` is empty.
    """
    if not skill.strip():
      raise ValueError("Skill name must be non-empty.")
    payload: dict[str, Any] = {"skill": skill.strip(), **kwargs}
    result = self._request_json("/skill", payload=payload)
    logging.info(
        "Executed skill %r (%s): %s",
        skill,
        result.get("status"),
        result.get("reason"),
    )
    return result
