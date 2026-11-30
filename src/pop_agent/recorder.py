"""Continuous background frame recorder and video renderer for SDLPoP runs."""

import io
from pathlib import Path
import shutil
import subprocess
import threading
import time

from absl import logging
from PIL import Image, ImageDraw, ImageFont

from pop_agent.pi_client import PiBridgeClient

DEFAULT_FFMPEG_BIN = Path(
    "/home/macsdev/.cache/ms-playwright/ffmpeg-1013/ffmpeg-linux"
)
_FONT_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")

_HUD_ACCENTS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("FIGHT", (244, 114, 182)),   # #f472b6 pink
    ("FLEE", (248, 113, 113)),    # #f87171 red
    ("PRESS", (251, 191, 36)),    # #fbbf24 amber
    ("DRINK", (52, 211, 153)),    # #34d399 emerald
    ("PICKUP", (52, 211, 153)),   # #34d399 emerald
    ("ENTER", (192, 132, 252)),   # #c084fc purple
    ("CLEARED", (74, 222, 128)),  # #4ade80 green
)
_DEFAULT_ACCENT = (56, 189, 248)  # #38bdf8 cyan


def _load_hud_font(size: int = 15) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
  """Loads DejaVuSans-Bold at ``size`` px, falling back to Pillow's default."""
  if _FONT_PATH.is_file():
    try:
      return ImageFont.truetype(str(_FONT_PATH), size=size)
    except OSError:
      pass
  return ImageFont.load_default()


def _hud_accent_color(label: str) -> tuple[int, int, int]:
  """Returns the RGB accent color cue for a HUD decision label."""
  upper = label.upper()
  for prefix, rgb in _HUD_ACCENTS:
    if prefix in upper:
      return rgb
  return _DEFAULT_ACCENT


def _stamp_hud(png_path: str | Path, text: str) -> Path:
  """Stamps a compact top-left decision pill onto a captured PNG frame."""
  path = Path(png_path)
  label = text.strip()
  if not label:
    return path

  font = _load_hud_font(15)
  accent = _hud_accent_color(label)
  with Image.open(path) as src:
    base = src.convert("RGBA")

  overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
  draw = ImageDraw.Draw(overlay)
  bx0, by0, bx1, by1 = draw.textbbox((0, 0), label, font=font)
  text_w, text_h = bx1 - bx0, by1 - by0
  pad_x, pad_y = 10, 6
  dot_d = 7
  dot_gap = 7
  x0, y0 = 10, 10
  x1 = x0 + pad_x * 2 + dot_d + dot_gap + text_w
  y1 = y0 + pad_y * 2 + text_h

  draw.rounded_rectangle(
      (x0, y0, x1, y1),
      radius=8,
      fill=(15, 23, 42, 200),
      outline=(*accent, 235),
      width=1,
  )
  dot_x = x0 + pad_x
  dot_y = y0 + (y1 - y0 - dot_d) // 2
  draw.ellipse((dot_x, dot_y, dot_x + dot_d, dot_y + dot_d), fill=(*accent, 255))
  text_x = dot_x + dot_d + dot_gap - bx0
  text_y = y0 + (y1 - y0 - text_h) // 2 - by0
  draw.text((text_x, text_y), label, font=font, fill=(248, 250, 252, 255))

  composited = Image.alpha_composite(base, overlay).convert("RGB")
  composited.save(path, format="PNG")
  return path


class BackgroundFrameRecorder:
  """Continuously captures PNG frames from the Pi bridge on a daemon thread."""

  def __init__(
      self,
      base_url: str,
      out_dir: str | Path,
      interval_s: float = 0.15,
      client: PiBridgeClient | None = None,
  ) -> None:
    """Initializes the recorder with bridge URL, output dir, and poll interval."""
    if interval_s <= 0.0:
      raise ValueError("interval_s must be positive.")
    self._out_dir = Path(out_dir)
    self._interval_s = interval_s
    self._client = client or PiBridgeClient(base_url=base_url, timeout_s=5.0)
    self._stop_event = threading.Event()
    self._lock = threading.Lock()
    self._thread: threading.Thread | None = None
    self._frames_saved = 0
    self._hud_text = ""

  def set_hud(self, text: str) -> None:
    """Sets the short decision label stamped on subsequent captured frames."""
    with self._lock:
      self._hud_text = text.strip()

  @property
  def out_dir(self) -> Path:
    """Returns the output directory path."""
    return self._out_dir

  @property
  def frames_saved(self) -> int:
    """Returns the number of frames successfully saved so far."""
    with self._lock:
      return self._frames_saved

  def start(self) -> "BackgroundFrameRecorder":
    """Creates ``out_dir`` and starts the background capture thread."""
    if self._thread is not None and self._thread.is_alive():
      return self
    self._out_dir.mkdir(parents=True, exist_ok=True)
    self._stop_event.clear()
    self._thread = threading.Thread(
        target=self._capture_loop, name="pop-frame-recorder", daemon=True
    )
    self._thread.start()
    return self

  def stop(self) -> int:
    """Signals the capture thread to stop, waits for exit, and returns count."""
    self._stop_event.set()
    if self._thread is not None:
      self._thread.join(timeout=5.0)
      self._thread = None
    return self.frames_saved

  def _capture_loop(self) -> None:
    """Repeatedly fetches live frames until stopped."""
    while not self._stop_event.is_set():
      t0 = time.monotonic()
      with self._lock:
        idx = self._frames_saved
        hud_text = self._hud_text
      frame_path = self._out_dir / f"frame_{idx:04d}.png"
      try:
        self._client.capture_frame(frame_path)
        if hud_text:
          _stamp_hud(frame_path, hud_text)
        with self._lock:
          self._frames_saved += 1
      except Exception as exc:  # pylint: disable=broad-except
        logging.warning("Background frame capture failed: %s", exc)
      remaining = max(0.0, self._interval_s - (time.monotonic() - t0))
      if self._stop_event.wait(timeout=remaining):
        break

  def __enter__(self) -> "BackgroundFrameRecorder":
    return self.start()

  def __exit__(self, *_: object) -> None:
    self.stop()


def _run_ffmpeg_pipe(frames: list[Path], cmd: list[str], dest: Path) -> Path:
  """Streams sorted PNG frames as MJPEG over stdin to an ffmpeg command."""
  dest.parent.mkdir(parents=True, exist_ok=True)
  proc = subprocess.Popen(
      cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
  )
  assert proc.stdin is not None
  try:
    for frame_path in frames:
      buf = io.BytesIO()
      with Image.open(frame_path) as img:
        img.convert("RGB").save(buf, format="JPEG", quality=92)
      proc.stdin.write(buf.getvalue())
    proc.stdin.close()
  except BrokenPipeError:
    pass
  stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
  proc.wait()
  if proc.returncode != 0:
    raise RuntimeError(
        f"ffmpeg failed ({proc.returncode}): "
        f"{stderr_bytes.decode('utf-8', errors='replace')}"
    )
  logging.info("Rendered %d frames to %s (%d bytes)", len(frames), dest, dest.stat().st_size)
  return dest


def _collect_frames(frames_dir: str | Path) -> list[Path]:
  """Returns sorted ``frame_*.png`` paths from ``frames_dir``."""
  frames = sorted(Path(frames_dir).glob("frame_*.png"))
  if not frames:
    raise FileNotFoundError(f"No frame_*.png files found in {frames_dir}")
  return frames


def render_webm(
    frames_dir: str | Path,
    out_webm: str | Path,
    fps: int = 8,
    ffmpeg_bin: str | Path = DEFAULT_FFMPEG_BIN,
) -> Path:
  """Encodes sequential ``frame_*.png`` images into a VP9 WebM video."""
  ffmpeg_path = Path(ffmpeg_bin)
  if not ffmpeg_path.is_file():
    raise FileNotFoundError(f"ffmpeg binary not found: {ffmpeg_path}")
  frames = _collect_frames(frames_dir)
  dest = Path(out_webm)
  cmd = [
      str(ffmpeg_path), "-y", "-f", "image2pipe", "-vcodec", "mjpeg",
      "-framerate", str(fps), "-i", "pipe:0", "-c:v", "libvpx-vp9",
      "-pix_fmt", "yuv420p", "-crf", "30", "-b:v", "0", str(dest),
  ]
  return _run_ffmpeg_pipe(frames, cmd, dest)


def render_mp4(
    frames_dir: str | Path,
    out_mp4: str | Path,
    fps: float = 6.0,
    ffmpeg_bin: str | Path | None = None,
) -> Path:
  """Encodes sequential ``frame_*.png`` images into an MP4 (H.264 or MPEG-4)."""
  resolved = (
      Path(ffmpeg_bin)
      if ffmpeg_bin is not None
      else Path(shutil.which("ffmpeg") or DEFAULT_FFMPEG_BIN)
  )
  if not resolved.is_file():
    raise FileNotFoundError(f"ffmpeg binary not found: {resolved}")
  enc_out = subprocess.run(
      [str(resolved), "-encoders"],
      capture_output=True,
      text=True,
      check=False,
  ).stdout
  if "libx264" in enc_out:
    codec_args = ["-c:v", "libx264", "-crf", "20", "-preset", "fast"]
  elif "mpeg4" in enc_out:
    codec_args = ["-c:v", "mpeg4", "-q:v", "4"]
  else:
    raise RuntimeError(
        f"No MP4 video encoder (libx264/mpeg4) supported by {resolved}."
    )
  frames = _collect_frames(frames_dir)
  dest = Path(out_mp4)
  cmd = [
      str(resolved), "-y", "-f", "image2pipe", "-vcodec", "mjpeg",
      "-framerate", str(fps), "-i", "pipe:0",
      *codec_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest),
  ]
  return _run_ffmpeg_pipe(frames, cmd, dest)


def finalize_video(
    rec: BackgroundFrameRecorder,
    frames_dir: str | Path,
    video_out: str | Path,
    cleared: bool = False,
) -> None:
  """Finalizes HUD label, stops recorder, and writes WebM (+ MP4 if supported)."""
  if cleared:
    rec.set_hud("LEVEL CLEARED")
    time.sleep(0.35)
  rec.stop()
  if rec.frames_saved <= 0:
    return
  out = Path(video_out)
  render_webm(frames_dir, out if out.suffix == ".webm" else out.with_suffix(".webm"))
  try:
    render_mp4(frames_dir, out.with_suffix(".mp4"))
  except (RuntimeError, FileNotFoundError) as exc:
    logging.warning("Skipping MP4 render: %s", exc)
