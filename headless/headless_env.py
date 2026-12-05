"""Fast frame-stepped Python wrapper over headless SDLPoP C physics."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import io
import os
from pathlib import Path
from typing import Any

from absl import logging

_TILE_CHARS: dict[int, str] = {
    0: "_",
    1: ".",
    2: "s",
    3: "P",
    4: "G",
    5: "=",
    6: "b",
    7: "t",
    8: "p",
    9: "_",
    10: "+",
    11: "L",
    12: "t",
    13: "M",
    14: "D",
    15: "B",
    16: "E",
    17: "E",
    18: "c",
    19: "T",
    20: "W",
    21: "X",
    22: "S",
    23: ".",
    24: ".",
    25: "P",
    26: "_",
    27: "_",
    28: "_",
    29: "_",
    30: "T",
}


class _PopCharState(ctypes.Structure):
  """C mirror of PopCharState matching SDLPoP char_type."""

  _pack_ = 1
  _fields_ = [
      ("frame", ctypes.c_uint8),
      ("x", ctypes.c_uint8),
      ("y", ctypes.c_uint8),
      ("direction", ctypes.c_int8),
      ("curr_col", ctypes.c_int8),
      ("curr_row", ctypes.c_int8),
      ("action", ctypes.c_uint8),
      ("fall_x", ctypes.c_int8),
      ("fall_y", ctypes.c_int8),
      ("room", ctypes.c_uint8),
      ("repeat", ctypes.c_uint8),
      ("charid", ctypes.c_uint8),
      ("sword", ctypes.c_uint8),
      ("alive", ctypes.c_int8),
      ("curr_seq", ctypes.c_uint16),
  ]


class _PopState(ctypes.Structure):
  """C mirror of PopState returned by pop_get_state."""

  _pack_ = 1
  _fields_ = [
      ("level", ctypes.c_int16),
      ("drawn_room", ctypes.c_int16),
      ("have_sword", ctypes.c_int16),
      ("hitp_curr", ctypes.c_int16),
      ("hitp_max", ctypes.c_int16),
      ("guardhp_curr", ctypes.c_int16),
      ("next_level", ctypes.c_int16),
      ("level_completed", ctypes.c_int16),
      ("kid", _PopCharState),
      ("guard", _PopCharState),
      ("room_links", ctypes.c_uint8 * 4),
      ("curr_fg", ctypes.c_uint8 * 30),
      ("curr_bg", ctypes.c_uint8 * 30),
      ("above_bottom_fg", ctypes.c_uint8 * 10),
      ("above_bottom_bg", ctypes.c_uint8 * 10),
      ("below_top_fg", ctypes.c_uint8 * 10),
      ("below_top_bg", ctypes.c_uint8 * 10),
      ("left_edge_fg", ctypes.c_uint8 * 3),
      ("left_edge_bg", ctypes.c_uint8 * 3),
      ("right_edge_fg", ctypes.c_uint8 * 3),
      ("right_edge_bg", ctypes.c_uint8 * 3),
      ("is_feather_fall", ctypes.c_int16),
  ]


def _tile_char(fg_byte: int, bg_byte: int) -> str:
  """Converts a raw SDLPoP fg/bg tile pair into the ASCII tile symbol."""
  tile_id = fg_byte & 0x1F
  if tile_id == 4:
    return "O" if bg_byte > 0 else "G"
  if tile_id == 10:
    ptype = bg_byte >> 3
    if ptype == 0:
      return "."
    if ptype == 1:
      return "+"
    if ptype == 2:
      return "H"
    if ptype == 3:
      return "F"
    if ptype == 5:
      return "-"
    return "~"
  return _TILE_CHARS.get(tile_id, "W")


def _decode_dir(direction: int) -> str:
  """Converts SDLPoP sbyte direction to 'R', 'L', or 'none'."""
  if direction == 0:
    return "R"
  if direction == -1:
    return "L"
  return "none"


def _unpack_kid(c: _PopCharState) -> dict[str, Any]:
  """Formats Kid's C character state into pi_bridge's schema."""
  return {
      "room": int(c.room),
      "col": int(c.curr_col),
      "row": int(c.curr_row),
      "x": int(c.x),
      "y": int(c.y),
      "dir": _decode_dir(int(c.direction)),
      "action": int(c.action),
      "alive": int(c.alive) < 0,
      "sword": int(c.sword),
      "charid": int(c.charid),
      "frame": int(c.frame),
      "fall_x": int(c.fall_x),
      "fall_y": int(c.fall_y),
      "curr_seq": int(c.curr_seq),
  }


_GLOBAL_PNG_DECODER_CB: Any = None


def _get_or_create_png_decoder(lib: Any) -> Any:
  """Returns a process-lifetime CFUNCTYPE PNG decoder callback."""
  global _GLOBAL_PNG_DECODER_CB
  if _GLOBAL_PNG_DECODER_CB is not None:
    return _GLOBAL_PNG_DECODER_CB

  from PIL import Image

  cb_type = ctypes.CFUNCTYPE(
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_uint8),
      ctypes.c_int,
  )

  def _decode_png(data_ptr: Any, size: int) -> int:
    if not data_ptr or size <= 0:
      return 0
    try:
      raw = ctypes.string_at(data_ptr, size)
      with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        if im.mode == "P":
          pal = im.getpalette() or []
          ncolors = min(256, len(pal) // 3)
          pal_rgba = bytearray(ncolors * 4)
          for i in range(ncolors):
            pal_rgba[i * 4 + 0] = pal[i * 3 + 0]
            pal_rgba[i * 4 + 1] = pal[i * 3 + 1]
            pal_rgba[i * 4 + 2] = pal[i * 3 + 2]
            pal_rgba[i * 4 + 3] = 255
          pix = im.tobytes()
          return int(
              lib.pop_create_surface_indexed8(
                  w, h, pix, w, bytes(pal_rgba), ncolors
              )
              or 0
          )
        rgba = im.convert("RGBA")
        pix = rgba.tobytes()
        return int(lib.pop_create_surface_rgba32(w, h, pix, w * 4) or 0)
    except Exception as exc:
      logging.warning("PNG decode callback failed: %s", exc)
      return 0

  _GLOBAL_PNG_DECODER_CB = cb_type(_decode_png)
  return _GLOBAL_PNG_DECODER_CB


class HeadlessSDLPoPEnv:
  """Frame-stepped headless SDLPoP environment backed by ctypes.

  Exposes authentic 1989 SDLPoP physics (`start_hitp=3`,
  `have_sword_from_level=2`) with zero rendering or wall-clock delays and
  read-only state snapshots matching `pi_bridge.py`'s `GET /state` schema.
  """

  def __init__(
      self,
      lib_path: str | Path | None = None,
      data_dir: str | Path | None = None,
      render_enabled: bool = False,
  ) -> None:
    """Loads libsdlpop_headless.so and initializes SDLPoP once.

    Args:
      lib_path: Optional path to `libsdlpop_headless.so`. Defaults to the
        library next to this module.
      data_dir: Optional path to the SDLPoP root or `data/` directory. Defaults
        to `headless/SDLPoP`.
      render_enabled: Whether to enable offscreen 320x200 software rendering.

    Raises:
      FileNotFoundError: If the shared library or SDLPoP data dir is missing.
      RuntimeError: If `pop_init` fails.
    """
    here = Path(__file__).resolve().parent
    resolved_lib = Path(lib_path) if lib_path else here / "libsdlpop_headless.so"
    if not resolved_lib.is_file():
      raise FileNotFoundError(
          f"Headless SDLPoP shared library not found: {resolved_lib}"
      )

    resolved_data = Path(data_dir) if data_dir else here / "SDLPoP"
    if not resolved_data.exists():
      raise FileNotFoundError(
          f"SDLPoP data directory not found: {resolved_data}"
      )

    self._lib = ctypes.CDLL(str(resolved_lib))
    self._bind_symbols()
    self._register_png_decoder()
    self._lib.pop_set_render_enabled(1 if render_enabled else 0)

    rc = self._lib.pop_init(str(resolved_data).encode("utf-8"))
    if rc != 0:
      raise RuntimeError(f"pop_init failed with exit code {rc}")

    self._snap_size = int(self._lib.pop_snapshot_size())
    self._state_buf = _PopState()
    self._fb_buf = (ctypes.c_uint8 * (320 * 200 * 3))()
    self._fb_w = ctypes.c_int(0)
    self._fb_h = ctypes.c_int(0)
    self._tick_callback: Callable[[], None] | None = None
    self._pid = os.getpid()
    self._last_step_status = 0
    logging.info(
        "Initialized HeadlessSDLPoPEnv (snapshot_bytes=%d)", self._snap_size
    )

  def _bind_symbols(self) -> None:
    """Configures ctypes argtypes/restypes for all C API functions."""
    self._lib.pop_init.argtypes = [ctypes.c_char_p]
    self._lib.pop_init.restype = ctypes.c_int

    self._lib.pop_reset.argtypes = [ctypes.c_int]
    self._lib.pop_reset.restype = ctypes.c_int

    self._lib.pop_step.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    self._lib.pop_step.restype = ctypes.c_int

    self._lib.pop_get_state.argtypes = [ctypes.POINTER(_PopState)]
    self._lib.pop_get_state.restype = ctypes.c_int

    self._lib.pop_snapshot_size.argtypes = []
    self._lib.pop_snapshot_size.restype = ctypes.c_int

    self._lib.pop_save_snapshot.argtypes = [ctypes.c_void_p, ctypes.c_int]
    self._lib.pop_save_snapshot.restype = ctypes.c_int

    self._lib.pop_load_snapshot.argtypes = [ctypes.c_void_p, ctypes.c_int]
    self._lib.pop_load_snapshot.restype = ctypes.c_int

    self._lib.pop_set_render_enabled.argtypes = [ctypes.c_int]
    self._lib.pop_set_render_enabled.restype = None

    self._lib.pop_get_framebuffer.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    self._lib.pop_get_framebuffer.restype = ctypes.c_int

    self._png_cb_type = ctypes.CFUNCTYPE(
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
    )
    self._lib.pop_set_png_decoder.argtypes = [self._png_cb_type]
    self._lib.pop_set_png_decoder.restype = None

    self._lib.pop_create_surface_indexed8.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    self._lib.pop_create_surface_indexed8.restype = ctypes.c_void_p

    self._lib.pop_create_surface_rgba32.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    self._lib.pop_create_surface_rgba32.restype = ctypes.c_void_p

    if hasattr(self._lib, "pop_has_native_sdl_image"):
      self._lib.pop_has_native_sdl_image.argtypes = []
      self._lib.pop_has_native_sdl_image.restype = ctypes.c_int

    if hasattr(self._lib, "pop_shutdown"):
      self._lib.pop_shutdown.argtypes = []
      self._lib.pop_shutdown.restype = None

  def _register_png_decoder(self) -> None:
    """Registers a Pillow PNG decoder callback unless native SDL2_image is linked."""
    has_native = getattr(self._lib, "pop_has_native_sdl_image", None)
    if has_native is not None and int(has_native()) != 0:
      return
    cb = _get_or_create_png_decoder(self._lib)
    self._lib.pop_set_png_decoder(cb)

  def set_render_enabled(self, enabled: bool) -> None:
    """Enables or disables offscreen software rendering in SDLPoP."""
    if enabled:
      self._register_png_decoder()
    self._lib.pop_set_render_enabled(1 if enabled else 0)

  def set_tick_callback(self, callback: Callable[[], None] | None) -> None:
    """Registers an optional callback invoked after each reset or step tick."""
    self._tick_callback = callback

  def get_framebuffer_rgb(self) -> tuple[bytes, int, int]:
    """Reads the current rendered 24-bit RGB framebuffer.

    Returns:
      Tuple of ``(rgb_bytes, width, height)`` in packed RGB24 row-major order.

    Raises:
      RuntimeError: If reading the framebuffer fails.
    """
    needed = len(self._fb_buf)
    written = self._lib.pop_get_framebuffer(
        self._fb_buf,
        needed,
        ctypes.byref(self._fb_w),
        ctypes.byref(self._fb_h),
    )
    w = int(self._fb_w.value)
    h = int(self._fb_h.value)
    if written == -2 and w > 0 and h > 0:
      needed = w * h * 3
      self._fb_buf = (ctypes.c_uint8 * needed)()
      written = self._lib.pop_get_framebuffer(
          self._fb_buf,
          needed,
          ctypes.byref(self._fb_w),
          ctypes.byref(self._fb_h),
      )
    if written < 0:
      raise RuntimeError(f"pop_get_framebuffer failed with code {written}")
    return ctypes.string_at(self._fb_buf, written), w, h

  @property
  def level_completed(self) -> bool:
    """Whether the most recent step transitioned to the next level."""
    return self._last_step_status == 1

  @property
  def next_level(self) -> int:
    """Returns `next_level` from the last read C state."""
    return int(self._state_buf.next_level)

  def get_raw_state(self) -> _PopState:
    """Refreshes and returns the underlying `_PopState` ctypes struct.

    Returns:
      Internal `_PopState` buffer populated by `pop_get_state`.

    Raises:
      RuntimeError: If `pop_get_state` fails.
    """
    rc = self._lib.pop_get_state(ctypes.byref(self._state_buf))
    if rc != 0:
      raise RuntimeError(f"pop_get_state failed with code {rc}")
    return self._state_buf

  def reset(self, level: int = 1) -> dict[str, Any]:
    """Resets the engine to the authentic start of `level` (1..14).

    Args:
      level: Prince of Persia level number in `[1, 14]`.

    Returns:
      Initial state dictionary matching `pi_bridge.py`'s `GET /state` schema.

    Raises:
      ValueError: If `level` is outside `1..14`.
      RuntimeError: If the underlying C reset fails.
    """
    if not 1 <= level <= 14:
      raise ValueError(f"level must be in 1..14, got {level}")
    rc = self._lib.pop_reset(int(level))
    if rc != 0:
      raise RuntimeError(f"pop_reset({level}) failed with code {rc}")
    self._last_step_status = 0
    if self._tick_callback is not None:
      self._tick_callback()
    return self.get_state()

  def step(
      self,
      left: bool = False,
      right: bool = False,
      up: bool = False,
      down: bool = False,
      shift: bool = False,
  ) -> dict[str, Any]:
    """Advances SDLPoP physics by exactly 1 tick (~1/12s game time).

    Args:
      left: Hold Left arrow key for this tick.
      right: Hold Right arrow key for this tick.
      up: Hold Up arrow key for this tick.
      down: Hold Down arrow key for this tick.
      shift: Hold Shift (action/step/sword) key for this tick.

    Returns:
      Updated state dictionary after the physics tick.

    Raises:
      RuntimeError: If `pop_step` returns an error code.
    """
    cx = (-1 if left else 0) + (1 if right else 0)
    cy = (-1 if up else 0) + (1 if down else 0)
    cs = 1 if shift else 0
    rc = self._lib.pop_step(cx, cy, cs)
    if rc < 0:
      raise RuntimeError(f"pop_step failed with code {rc}")
    self._last_step_status = rc
    if self._tick_callback is not None:
      self._tick_callback()
    return self.get_state()

  def step_raw_fast(
      self,
      left: bool = False,
      right: bool = False,
      up: bool = False,
      down: bool = False,
      shift: bool = False,
  ) -> int:
    """Advances 1 physics tick without constructing Python state dicts.

    Args:
      left: Hold Left arrow key.
      right: Hold Right arrow key.
      up: Hold Up arrow key.
      down: Hold Down arrow key.
      shift: Hold Shift key.

    Returns:
      Status code from `pop_step` (0=normal, 1=level completed, 2=restarted).
    """
    cx = (-1 if left else 0) + (1 if right else 0)
    cy = (-1 if up else 0) + (1 if down else 0)
    cs = 1 if shift else 0
    rc = self._lib.pop_step(cx, cy, cs)
    if rc < 0:
      raise RuntimeError(f"pop_step failed with code {rc}")
    self._last_step_status = rc
    if self._tick_callback is not None:
      self._tick_callback()
    return rc

  def get_state(self) -> dict[str, Any]:
    """Reads current read-only game state in `pi_bridge.py` schema.

    Returns:
      State dictionary with `level`, `drawn_room`, `have_sword`, `hitp_curr`,
      `hitp_max`, `guardhp_curr`, `kid`, `guard`, `room_links`,
      `above_bottom_row`, `below_top_row`, `left_edge_col`, `right_edge_col`,
      `grid`, `grid_overlay`, and `gates`.

    Raises:
      RuntimeError: If `pop_get_state` fails.
    """
    rc = self._lib.pop_get_state(ctypes.byref(self._state_buf))
    if rc != 0:
      raise RuntimeError(f"pop_get_state failed with code {rc}")
    s = self._state_buf

    kid = _unpack_kid(s.kid)
    guard_raw = s.guard
    guardhp_curr = int(s.guardhp_curr)
    guard = {
        "room": int(guard_raw.room),
        "col": int(guard_raw.curr_col),
        "row": int(guard_raw.curr_row),
        "x": int(guard_raw.x),
        "y": int(guard_raw.y),
        "dir": _decode_dir(int(guard_raw.direction)),
        "alive": int(guard_raw.alive) < 0,
        "hp": guardhp_curr,
        "action": int(guard_raw.action),
        "charid": int(guard_raw.charid),
    }

    drawn_room = int(s.drawn_room)
    room_links = {
        "left": int(s.room_links[0]),
        "right": int(s.room_links[1]),
        "up": int(s.room_links[2]),
        "down": int(s.room_links[3]),
    }

    grid: list[str] = []
    grid_overlay: list[str] = []
    gates: list[dict[str, Any]] = []
    above_bottom_row = ""
    below_top_row = ""
    left_edge_col = ""
    right_edge_col = ""

    if 1 <= drawn_room <= 24:
      curr_fg = s.curr_fg
      curr_bg = s.curr_bg
      for r in range(3):
        row_chars: list[str] = []
        base = 10 * r
        for c in range(10):
          idx = base + c
          fg_val = curr_fg[idx]
          bg_val = curr_bg[idx]
          tile_id = fg_val & 0x1F
          row_chars.append(_tile_char(fg_val, bg_val))
          if tile_id in (4, 16, 17):
            gates.append({
                "col": c,
                "row": r,
                "tile_id": tile_id,
                "type": "gate" if tile_id == 4 else "exit_door",
                "bg": bg_val,
                "is_open": bool(bg_val > 0),
            })
        grid.append("".join(row_chars))

      if 1 <= room_links["up"] <= 24:
        above_bottom_row = "".join(
            _tile_char(s.above_bottom_fg[i], s.above_bottom_bg[i])
            for i in range(10)
        )
      if 1 <= room_links["down"] <= 24:
        below_top_row = "".join(
            _tile_char(s.below_top_fg[i], s.below_top_bg[i])
            for i in range(10)
        )
      if 1 <= room_links["left"] <= 24:
        left_edge_col = "".join(
            _tile_char(s.left_edge_fg[r], s.left_edge_bg[r])
            for r in range(3)
        )
      if 1 <= room_links["right"] <= 24:
        right_edge_col = "".join(
            _tile_char(s.right_edge_fg[r], s.right_edge_bg[r])
            for r in range(3)
        )

      overlay_rows = [list(line) for line in grid]
      if guard["alive"] and guard["room"] == drawn_room:
        if 0 <= guard["row"] < 3 and 0 <= guard["col"] < 10:
          overlay_rows[guard["row"]][guard["col"]] = "E"
      if kid["room"] == drawn_room:
        if 0 <= kid["row"] < 3 and 0 <= kid["col"] < 10:
          overlay_rows[kid["row"]][kid["col"]] = "K"
      grid_overlay = ["".join(line) for line in overlay_rows]

    return {
        "ok": True,
        "pid": self._pid,
        "level": int(s.level),
        "drawn_room": drawn_room,
        "have_sword": int(s.have_sword),
        "hitp_curr": int(s.hitp_curr),
        "hitp_max": int(s.hitp_max),
        "guardhp_curr": guardhp_curr,
        "is_feather_fall": int(s.is_feather_fall),
        "kid": kid,
        "guard": guard,
        "room_links": room_links,
        "above_bottom_row": above_bottom_row,
        "below_top_row": below_top_row,
        "left_edge_col": left_edge_col,
        "right_edge_col": right_edge_col,
        "grid": grid,
        "grid_overlay": grid_overlay,
        "gates": gates,
    }

  def save_snapshot(self) -> bytes:
    """Captures the full deterministic engine state into an in-memory buffer.

    Returns:
      Opaque snapshot bytes suitable for `load_snapshot()`.

    Raises:
      RuntimeError: If `pop_save_snapshot` fails.
    """
    buf = ctypes.create_string_buffer(self._snap_size)
    written = self._lib.pop_save_snapshot(buf, self._snap_size)
    if written != self._snap_size:
      raise RuntimeError(
          f"pop_save_snapshot failed (wrote {written}, expected {self._snap_size})"
      )
    return buf.raw

  def load_snapshot(self, snap: bytes) -> None:
    """Restores engine state deterministically from `save_snapshot()` bytes.

    Args:
      snap: Snapshot bytes previously returned by `save_snapshot()`.

    Raises:
      ValueError: If `snap` has an invalid length.
      RuntimeError: If `pop_load_snapshot` fails.
    """
    if len(snap) != self._snap_size:
      raise ValueError(
          f"Invalid snapshot length {len(snap)}, expected {self._snap_size}"
      )
    buf = ctypes.create_string_buffer(snap, self._snap_size)
    rc = self._lib.pop_load_snapshot(buf, self._snap_size)
    if rc != 0:
      raise RuntimeError(f"pop_load_snapshot failed with code {rc}")
    self._last_step_status = 0
    if self._tick_callback is not None:
      self._tick_callback()
