"""Abseil CLI entrypoint for controlling SDLPoP via the Raspberry Pi bridge."""

from collections.abc import Sequence
import json
import sys
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging

from pop_agent.decisions_policy import DecisionsPolicy
from pop_agent.decisions_policy import run_decisions_loop
from pop_agent.pi_client import PiBridgeClient
from pop_agent.room_goals_policy import RoomGoalsPolicy
from pop_agent.room_goals_policy import run_room_goals_loop
from pop_agent.strategist import StrategistPlanner

FLAGS = flags.FLAGS

flags.DEFINE_string(
    "base_url",
    "http://192.168.86.57:8765",
    "Base HTTP URL of the Raspberry Pi bridge.",
)
flags.DEFINE_enum(
    "mode",
    "snap",
    ["snap", "macro", "events", "decisions", "room_goals"],
    "Operation mode: snap, macro, events, decisions, or room_goals.",
)
flags.DEFINE_integer(
    "max_turns",
    80,
    "Maximum decision turns when --mode=decisions.",
    lower_bound=1,
)
flags.DEFINE_string(
    "record_dir",
    "",
    "Optional directory to save continuous PNG frames when --mode=decisions.",
)
flags.DEFINE_string(
    "planner_model",
    "gemini-3.1-flash-lite",
    "High-level strategist model for Two-Speed Hybrid mode (empty disables).",
)
flags.DEFINE_boolean(
    "hybrid",
    True,
    "Enable Two-Speed Hybrid strategist + decisions executor in --mode=decisions.",
)
flags.DEFINE_string(
    "macro",
    "",
    "Macro name to execute when --mode=macro.",
)
flags.DEFINE_string(
    "events",
    "",
    "JSON array of event objects to execute when --mode=events.",
)
flags.DEFINE_float(
    "wait",
    0.0,
    "Seconds to wait after macro/events before capturing --out.",
    lower_bound=0.0,
)
flags.DEFINE_string(
    "out",
    "",
    "Output PNG path. Required for --mode=snap; optional post-action snap otherwise.",
)
flags.DEFINE_float(
    "timeout",
    35.0,
    "HTTP request timeout in seconds.",
    lower_bound=0.1,
)


def _parse_events_flag(raw_events: str) -> list[dict[str, Any]]:
  """Parses and validates the ``--events`` JSON array string.

  Args:
    raw_events: JSON string encoding a list of event dicts.

  Returns:
    Validated list of event dictionaries.

  Raises:
    app.UsageError: If ``raw_events`` is empty or not a JSON list of dicts.
  """
  if not raw_events.strip():
    raise app.UsageError("--events is required when --mode=events.")
  try:
    parsed = json.loads(raw_events)
  except json.JSONDecodeError as exc:
    raise app.UsageError(f"Invalid --events JSON: {exc}") from exc

  if not isinstance(parsed, list) or not all(isinstance(item, dict) for item in parsed):
    raise app.UsageError("--events must be a JSON array of objects.")
  return parsed


def run_cli(client: PiBridgeClient) -> None:
  """Executes the configured CLI mode against ``client``.

  Args:
    client: Configured ``PiBridgeClient`` instance.

  Raises:
    app.UsageError: If required mode flags are missing or invalid.
  """
  if FLAGS.mode == "snap":
    out_path = FLAGS.out or "frame.png"
    saved = client.capture_frame(out_path)
    logging.info("Saved frame to %s", saved)
    return

  if FLAGS.mode == "decisions":
    policy = DecisionsPolicy()
    planner = (
        StrategistPlanner(model=FLAGS.planner_model.strip())
        if FLAGS.hybrid and FLAGS.planner_model.strip()
        else None
    )
    summary = run_decisions_loop(
        bridge=client,
        policy=policy,
        max_turns=FLAGS.max_turns,
        record_dir=FLAGS.record_dir.strip() or None,
        planner=planner,
    )
    print(json.dumps(summary))
    return

  if FLAGS.mode == "room_goals":
    summary = run_room_goals_loop(
        bridge=client,
        policy=RoomGoalsPolicy(),
        max_turns=FLAGS.max_turns,
        record_dir=FLAGS.record_dir.strip() or None,
    )
    print(json.dumps(summary))
    return

  if FLAGS.mode == "macro":
    if not FLAGS.macro.strip():
      raise app.UsageError("--macro is required when --mode=macro.")
    response = client.send_macro(FLAGS.macro)
    print(json.dumps(response))
  elif FLAGS.mode == "events":
    events = _parse_events_flag(FLAGS.events)
    response = client.send_events(events)
    print(json.dumps(response))

  if FLAGS.wait > 0.0:
    time.sleep(FLAGS.wait)

  if FLAGS.out.strip():
    saved = client.capture_frame(FLAGS.out)
    logging.info("Saved post-action frame to %s", saved)


def main(argv: Sequence[str]) -> None:
  """Abseil main function."""
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  client = PiBridgeClient(base_url=FLAGS.base_url, timeout_s=FLAGS.timeout)
  run_cli(client)


def entry_point() -> None:
  """Console script entrypoint for ``pop-agent``."""
  sys.exit(app.run(main))


if __name__ == "__main__":
  entry_point()
