#!/usr/bin/env python3
"""Lightweight Dispmanx + /dev/uinput + /proc/mem HTTP bridge for RetroPie."""

import fcntl
import json
import os
import signal
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "0.0.0.0"
PORT = 8765
SNAP_BIN = "/home/pi/pop_bridge/pi_snap"
UINPUT_PATH = "/dev/uinput"

# Linux input/uinput constants (32-bit ARM / armv6l ABI verified)
EV_SYN = 0x00
EV_KEY = 0x01
SYN_REPORT = 0

UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565
UI_DEV_CREATE = 0x5501
UI_DEV_DESTROY = 0x5502

BUS_USB = 0x03

KEY_CODES = {
    "LEFT": 105,
    "RIGHT": 106,
    "UP": 103,
    "DOWN": 108,
    "LEFTSHIFT": 42,
    "SHIFT": 42,
    "LEFTCTRL": 29,
    "CTRL": 29,
    "ESC": 1,
    "ENTER": 28,
    "SPACE": 57,
    "A": 30,
    "L": 38,
    "R": 19,
    "F6": 64,
    "F9": 67,
    "TAB": 15,
}

REGISTERED_KEYS = sorted(set(KEY_CODES.values()))

MACROS = {
    "step_left": [
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.12},
        {"key": "LEFT", "down": True},
        {"sleep": 0.10},
        {"key": "LEFT", "down": False},
        {"sleep": 0.02},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "step_right": [
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.12},
        {"key": "RIGHT", "down": True},
        {"sleep": 0.10},
        {"key": "RIGHT", "down": False},
        {"sleep": 0.02},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "run_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.60},
        {"key": "LEFT", "down": False},
    ],
    "run_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.60},
        {"key": "RIGHT", "down": False},
    ],
    "run_short_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.25},
        {"key": "LEFT", "down": False},
    ],
    "run_short_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.25},
        {"key": "RIGHT", "down": False},
    ],
    "turn_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.05},
        {"key": "LEFT", "down": False},
    ],
    "turn_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.05},
        {"key": "RIGHT", "down": False},
    ],
    "climb_up": [
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
    ],
    "drop_hang": [
        {"key": "DOWN", "down": True},
        {"sleep": 0.15},
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.25},
        {"key": "DOWN", "down": False},
        {"sleep": 0.15},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "stand_jump_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.05},
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
        {"key": "LEFT", "down": False},
    ],
    "stand_jump_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.05},
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
        {"key": "RIGHT", "down": False},
    ],
    "run_jump_left": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.45},
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
        {"sleep": 0.20},
        {"key": "LEFT", "down": False},
    ],
    "run_jump_right": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.45},
        {"key": "UP", "down": True},
        {"sleep": 0.20},
        {"key": "UP", "down": False},
        {"sleep": 0.20},
        {"key": "RIGHT", "down": False},
    ],
    "pickup": [
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.12},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "strike": [
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.10},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "parry": [
        {"key": "UP", "down": True},
        {"sleep": 0.10},
        {"key": "UP", "down": False},
    ],
    "parry_strike": [
        {"key": "UP", "down": True},
        {"sleep": 0.10},
        {"key": "UP", "down": False},
        {"sleep": 0.12},
        {"key": "LEFTSHIFT", "down": True},
        {"sleep": 0.10},
        {"key": "LEFTSHIFT", "down": False},
    ],
    "advance": [
        {"key": "RIGHT", "down": True},
        {"sleep": 0.10},
        {"key": "RIGHT", "down": False},
    ],
    "step_back": [
        {"key": "LEFT", "down": True},
        {"sleep": 0.10},
        {"key": "LEFT", "down": False},
    ],
    "sheathe": [
        {"key": "DOWN", "down": True},
        {"sleep": 0.12},
        {"key": "DOWN", "down": False},
    ],
    "quicksave": [
        {"key": "F6", "down": True},
        {"sleep": 0.08},
        {"key": "F6", "down": False},
    ],
    "quickload": [
        {"key": "F9", "down": True},
        {"sleep": 0.08},
        {"key": "F9", "down": False},
    ],
    "restart_level": [
        {"key": "LEFTCTRL", "down": True},
        {"sleep": 0.04},
        {"key": "A", "down": True},
        {"sleep": 0.08},
        {"key": "A", "down": False},
        {"sleep": 0.04},
        {"key": "LEFTCTRL", "down": False},
    ],
    "pause_toggle": [
        {"key": "ESC", "down": True},
        {"sleep": 0.08},
        {"key": "ESC", "down": False},
    ],
}


def resolve_key_code(name):
    if not isinstance(name, str):
        raise ValueError("key must be a string")
    norm = name.strip().upper()
    if norm.startswith("KEY_"):
        norm = norm[4:]
    if norm not in KEY_CODES:
        raise ValueError("unsupported key: %r" % (name,))
    return KEY_CODES[norm]


class VirtualKeyboard:
    """Persistent /dev/uinput virtual keyboard device."""

    def __init__(self):
        self._lock = threading.Lock()
        self._fd = os.open(UINPUT_PATH, os.O_WRONLY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self._fd, UI_SET_EVBIT, EV_KEY)
            fcntl.ioctl(self._fd, UI_SET_EVBIT, EV_SYN)
            for code in REGISTERED_KEYS:
                fcntl.ioctl(self._fd, UI_SET_KEYBIT, code)

            # struct uinput_user_dev (1116 bytes on 32-bit ARM)
            name_bytes = b"pop-bridge-kbd".ljust(80, b"\x00")[:80]
            dev_id = struct.pack("HHHHI", BUS_USB, 0x1234, 0x5678, 1, 0)
            abs_zeros = b"\x00" * (64 * 4 * 4)
            uinput_user_dev = name_bytes + dev_id + abs_zeros
            assert len(uinput_user_dev) == 1116
            os.write(self._fd, uinput_user_dev)
            fcntl.ioctl(self._fd, UI_DEV_CREATE)
            time.sleep(0.2)
        except Exception:
            os.close(self._fd)
            self._fd = None
            raise

    def _emit(self, ev_type, code, value):
        now = time.time()
        sec = int(now)
        usec = int((now - sec) * 1000000)
        pkt = struct.pack("llHHi", sec, usec, ev_type, code, value)
        os.write(self._fd, pkt)

    def send_key(self, code, down):
        val = 1 if down else 0
        self._emit(EV_KEY, code, val)
        self._emit(EV_SYN, SYN_REPORT, 0)

    def send_key_name(self, name, down):
        self.send_key(resolve_key_code(name), down)

    def release_keys(self, key_names):
        for name in key_names:
            try:
                self.send_key_name(name, False)
            except OSError:
                pass

    def execute_events(self, events):
        if not isinstance(events, list):
            raise ValueError("events must be a list")
        parsed = []
        for ev in events:
            if not isinstance(ev, dict):
                raise ValueError("each event must be an object")
            if "sleep" in ev:
                dur = float(ev["sleep"])
                if dur < 0 or dur > 10.0:
                    raise ValueError("sleep must be between 0 and 10 seconds")
                parsed.append(("sleep", dur))
            elif "key" in ev:
                code = resolve_key_code(ev["key"])
                down = bool(ev.get("down", True))
                parsed.append(("key", code, down))
            else:
                raise ValueError("event must contain key or sleep")

        with self._lock:
            for item in parsed:
                if item[0] == "sleep":
                    time.sleep(item[1])
                else:
                    self.send_key(item[1], item[2])
        return len(parsed)

    def close(self):
        with self._lock:
            if self._fd is not None:
                try:
                    fcntl.ioctl(self._fd, UI_DEV_DESTROY)
                except OSError:
                    pass
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None


# SDLPoP /opt/retropie/ports/sdlpop/prince ELF symbol addresses (verified via readelf -s)
ADDR_KID = 0x000D0794
ADDR_CURRENT_LEVEL = 0x000648DA
ADDR_LEVEL = 0x000D20F0
ADDR_HAVE_SWORD = 0x000D2A06
ADDR_DRAWN_ROOM = 0x000D30E4
ADDR_HITP_CURR = 0x000D3A56
ADDR_HITP_MAX = 0x000D077C
ADDR_GUARDHP_CURR = 0x000D3B62
ADDR_GUARD = 0x000D3B6C

TILE_CHARS = {
    0: "_",
    1: ".",
    2: "s",
    3: "P",
    4: "G",
    5: "=",
    6: "b",
    7: "t",
    8: "p",
    9: "p",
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
}


def _tile_char(fg_byte, bg_byte):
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
        if ptype == 5:
            return "-"
        return "~"
    return TILE_CHARS.get(tile_id, "W")


def _read_mem(mem_file, addr, size):
    mem_file.seek(addr)
    data = mem_file.read(size)
    if len(data) != size:
        raise IOError("short read at 0x%x (%d/%d)" % (addr, len(data), size))
    return data


def _unpack_char(raw):
    (
        frame,
        x,
        y,
        direction,
        curr_col,
        curr_row,
        action,
        fall_x,
        fall_y,
        room,
        repeat,
        charid,
        sword,
        alive,
        curr_seq,
    ) = struct.unpack("<BBBbbbBbbBBBBbH", raw)
    return {
        "room": room,
        "col": curr_col,
        "row": curr_row,
        "x": x,
        "y": y,
        "dir": "R" if direction == 0 else ("L" if direction == -1 else "none"),
        "action": action,
        "alive": alive < 0,
        "sword": sword,
        "charid": charid,
        "frame": frame,
        "fall_x": fall_x,
        "fall_y": fall_y,
        "curr_seq": curr_seq,
    }


_cached_pid = None


def _get_prince_pid():
    global _cached_pid
    if _cached_pid is not None:
        try:
            with open("/proc/%d/comm" % _cached_pid, "r") as f:
                if f.read().strip() == "prince":
                    return _cached_pid
        except OSError:
            _cached_pid = None
    out = subprocess.check_output(["pgrep", "-n", "prince"], timeout=2).strip()
    _cached_pid = int(out)
    return _cached_pid


def _read_raw_snapshot(mem_file):
    current_level = struct.unpack("<h", _read_mem(mem_file, ADDR_CURRENT_LEVEL, 2))[0]
    have_sword = struct.unpack("<h", _read_mem(mem_file, ADDR_HAVE_SWORD, 2))[0]
    drawn_room = struct.unpack("<h", _read_mem(mem_file, ADDR_DRAWN_ROOM, 2))[0]
    hitp_curr = struct.unpack("<h", _read_mem(mem_file, ADDR_HITP_CURR, 2))[0]
    hitp_max = struct.unpack("<h", _read_mem(mem_file, ADDR_HITP_MAX, 2))[0]
    guardhp_curr = struct.unpack("<h", _read_mem(mem_file, ADDR_GUARDHP_CURR, 2))[0]
    kid = _unpack_char(_read_mem(mem_file, ADDR_KID, 16))
    guard_full = _unpack_char(_read_mem(mem_file, ADDR_GUARD, 16))
    level_raw = _read_mem(mem_file, ADDR_LEVEL, 2305)
    return {
        "level": current_level,
        "have_sword": have_sword,
        "drawn_room": drawn_room,
        "hitp_curr": hitp_curr,
        "hitp_max": hitp_max,
        "guardhp_curr": guardhp_curr,
        "kid": kid,
        "guard_full": guard_full,
        "level_raw": level_raw,
    }


def _room_links(level_raw, room):
    if not (1 <= room <= 24):
        return {"left": 0, "right": 0, "up": 0, "down": 0}
    link_off = 1952 + 4 * (room - 1)
    left, right, up, down = struct.unpack("<4B", level_raw[link_off:link_off + 4])
    return {"left": left, "right": right, "up": up, "down": down}


def _tile_at(level_raw, room, row, col):
    if not (1 <= room <= 24) or not (0 <= row < 3):
        return 20, 0
    if col < 0:
        left = _room_links(level_raw, room)["left"]
        if 1 <= left <= 24 and col >= -10:
            room, col = left, 10 + col
        else:
            return 20, 0
    elif col >= 10:
        right = _room_links(level_raw, room)["right"]
        if 1 <= right <= 24 and col < 20:
            room, col = right, col - 10
        else:
            return 20, 0
    idx = 30 * (room - 1) + 10 * row + col
    return level_raw[idx] & 0x1F, level_raw[720 + idx]


def _is_blocking(tile_id, bg):
    return tile_id == 20 or (tile_id == 4 and bg == 0)


def _is_walk_hazard(level_raw, room, row, col, tile_id):
    if tile_id in (0, 2):
        return True
    if tile_id == 11 and row < 2:
        below_tid, _ = _tile_at(level_raw, room, row + 1, col)
        return below_tid in (0, 2)
    return False


def _is_safe_border_drop(level_raw, room, row, col, tile_id):
    if col not in (-1, 10) or tile_id != 0 or row >= 2:
        return False
    btid, bbg = _tile_at(level_raw, room, row + 1, col)
    return btid not in (0, 2, 6, 11) and not _is_blocking(btid, bbg)


def _is_at_tile_edge(k, dir_str):
    x_in_tile = (k["x"] - 58) % 14
    return (
        (dir_str == "R" and (x_in_tile >= 9 or (0 <= k["col"] <= 9 and k["x"] >= 58 + (k["col"] + 1) * 14 - 5)))
        or (dir_str == "L" and x_in_tile <= 5)
    )


def _chomper_safe(bg, two_away=False, running=False):
    phase = bg & 0x7F
    if running or two_away:
        return 3 <= phase <= 9
    return 3 <= phase <= 4


def _wait_chomper_safe(mem_file, room, row, col, timeout=2.5):
    """Waits for chomper re-open edge (phase 3-4) or safe dormant phase (3-7 unchanged >=0.55s)."""
    deadline = time.monotonic() + timeout
    first_phase = None
    first_t = None
    while time.monotonic() < deadline:
        snap = _read_raw_snapshot(mem_file)
        if not snap["kid"]["alive"]:
            return snap
        tid, bg = _tile_at(snap["level_raw"], room, row, col)
        if tid != 18:
            return snap
        phase = bg & 0x7F
        now = time.monotonic()
        if 3 <= phase <= 4:
            return snap
        if phase != first_phase:
            first_phase, first_t = phase, now
        elif now - first_t >= 0.55 and 3 <= phase <= 7:
            return snap
        time.sleep(0.025)
    return _read_raw_snapshot(mem_file)


def _format_state(pid, snap):
    kid = snap["kid"]
    guard_full = snap["guard_full"]
    guardhp_curr = snap["guardhp_curr"]
    drawn_room = snap["drawn_room"]
    level_raw = snap["level_raw"]

    guard = {
        "room": guard_full["room"],
        "col": guard_full["col"],
        "row": guard_full["row"],
        "x": guard_full["x"],
        "y": guard_full["y"],
        "dir": guard_full["dir"],
        "alive": guard_full["alive"],
        "hp": guardhp_curr,
        "action": guard_full["action"],
        "charid": guard_full["charid"],
    }

    room_links = _room_links(level_raw, drawn_room)
    grid = []
    grid_overlay = []
    gates = []
    above_bottom_row = ""
    below_top_row = ""
    left_edge_col = ""
    right_edge_col = ""

    if 1 <= drawn_room <= 24:
        tile_off = 30 * (drawn_room - 1)
        fg_slice = level_raw[tile_off:tile_off + 30]
        bg_slice = level_raw[720 + tile_off:720 + tile_off + 30]

        for r in range(3):
            row_chars = []
            for c in range(10):
                idx = 10 * r + c
                tile_id = fg_slice[idx] & 0x1F
                bg_val = bg_slice[idx]
                row_chars.append(_tile_char(fg_slice[idx], bg_val))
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
            up_off = 30 * (room_links["up"] - 1)
            above_slice = level_raw[up_off + 20:up_off + 30]
            above_bg = level_raw[720 + up_off + 20:720 + up_off + 30]
            above_bottom_row = "".join(
                _tile_char(fg, bg) for fg, bg in zip(above_slice, above_bg)
            )

        if 1 <= room_links["down"] <= 24:
            down_off = 30 * (room_links["down"] - 1)
            below_slice = level_raw[down_off:down_off + 10]
            below_bg = level_raw[720 + down_off:720 + down_off + 10]
            below_top_row = "".join(
                _tile_char(fg, bg) for fg, bg in zip(below_slice, below_bg)
            )

        if 1 <= room_links["left"] <= 24:
            left_off = 30 * (room_links["left"] - 1)
            left_edge_col = "".join(
                _tile_char(
                    level_raw[left_off + 10 * r + 9],
                    level_raw[720 + left_off + 10 * r + 9],
                )
                for r in range(3)
            )

        if 1 <= room_links["right"] <= 24:
            right_off = 30 * (room_links["right"] - 1)
            right_edge_col = "".join(
                _tile_char(
                    level_raw[right_off + 10 * r],
                    level_raw[720 + right_off + 10 * r],
                )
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
        "pid": pid,
        "level": snap["level"],
        "drawn_room": drawn_room,
        "have_sword": snap["have_sword"],
        "hitp_curr": snap["hitp_curr"],
        "hitp_max": snap["hitp_max"],
        "guardhp_curr": guardhp_curr,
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


def read_sdlpop_state():
    pid = _get_prince_pid()
    with open("/proc/%d/mem" % pid, "rb") as mem_file:
        snap = _read_raw_snapshot(mem_file)
    return _format_state(pid, snap)


def _dir_key(dir_str):
    return "RIGHT" if dir_str == "R" else "LEFT"


def _turn_to(kbd, mem_file, dir_str):
    snap = _read_raw_snapshot(mem_file)
    if snap["kid"]["dir"] == dir_str and snap["kid"]["action"] == 0:
        return snap
    key = _dir_key(dir_str)
    for _ in range(2):
        snap = _read_raw_snapshot(mem_file)
        if snap["kid"]["dir"] == dir_str and snap["kid"]["action"] == 0:
            return snap
        already_dir = snap["kid"]["dir"] == dir_str
        if not already_dir:
            k_turn = snap["kid"]
            cur_d = k_turn["dir"]
            opp_c = k_turn["col"] + (1 if cur_d == "R" else -1)
            xin_t = (k_turn["x"] - 58) % 14
            edge_pit = (
                cur_d in ("R", "L")
                and k_turn["action"] == 0
                and ((cur_d == "R" and xin_t >= 8) or (cur_d == "L" and xin_t <= 6))
                and _tile_at(snap["level_raw"], k_turn["room"], k_turn["row"], opp_c)[0] in (0, 2, 11)
            )
            if edge_pit:
                kbd.send_key_name("LEFTSHIFT", True)
                time.sleep(0.05)
            kbd.send_key_name(key, True)
            time.sleep(0.09)
            kbd.send_key_name(key, False)
            if edge_pit:
                kbd.send_key_name("LEFTSHIFT", False)
        deadline = time.monotonic() + (0.35 if already_dir else 0.85)
        while time.monotonic() < deadline:
            time.sleep(0.02)
            snap = _read_raw_snapshot(mem_file)
            if snap["kid"]["dir"] == dir_str and snap["kid"]["action"] == 0:
                return snap
    return snap


def _has_undrunk_potion_near(level_raw, room, row, col):
    for dc in (-1, 0, 1):
        tid, bg = _tile_at(level_raw, room, row, col + dc)
        if tid == 10 and (bg >> 3) > 0:
            return True
    return False


def _tap_step_no_shift(kbd, dir_str, hold_s=0.08):
    key = _dir_key(dir_str)
    kbd.send_key_name(key, True)
    time.sleep(hold_s)
    kbd.send_key_name(key, False)


def _careful_step(kbd, dir_str, hold_s=0.10, shift_tail_s=0.30, pre_sleep_s=0.12):
    key = _dir_key(dir_str)
    kbd.send_key_name("LEFTSHIFT", True)
    time.sleep(pre_sleep_s)
    kbd.send_key_name(key, True)
    time.sleep(hold_s)
    kbd.send_key_name(key, False)
    time.sleep(shift_tail_s)
    kbd.send_key_name("LEFTSHIFT", False)


def _wait_settled(mem_file, max_s=0.45):
    deadline = time.monotonic() + max_s
    snap = _read_raw_snapshot(mem_file)
    while time.monotonic() < deadline:
        if snap["kid"]["action"] == 0 and snap["kid"]["fall_y"] == 0:
            break
        time.sleep(0.02)
        snap = _read_raw_snapshot(mem_file)
    return snap


def _wait_true_idle(mem_file, max_s=0.65):
    deadline = time.monotonic() + max_s
    snap = _read_raw_snapshot(mem_file)
    idle_streak = 0
    last_seq = snap["kid"]["curr_seq"]
    while time.monotonic() < deadline:
        k = snap["kid"]
        if k["action"] == 0 and k["fall_y"] == 0:
            if k["curr_seq"] == 6563:
                return snap
            if k["curr_seq"] == last_seq:
                idle_streak += 1
                if idle_streak >= 5:
                    return snap
            else:
                idle_streak = 0
                last_seq = k["curr_seq"]
        else:
            idle_streak = 0
            last_seq = k["curr_seq"]
        time.sleep(0.025)
        snap = _read_raw_snapshot(mem_file)
    return snap


def _cross_chomper_tile(kbd, mem_file, start_room, start_row, ch_col, step_dir, on_tile=False):
    """Waits for chomper safe opening (unless already on tile 18) and runs well clear past jaws."""
    step_delta = 1 if step_dir == "R" else -1
    dir_key = _dir_key(step_dir)
    _turn_to(kbd, mem_file, step_dir)
    waited_s = 0.0
    if not on_tile:
        w_t0 = time.monotonic()
        snap_c = _wait_chomper_safe(mem_file, start_room, start_row, ch_col)
        waited_s = time.monotonic() - w_t0
        if not snap_c["kid"]["alive"]:
            return "stopped", "died", waited_s
    else:
        snap_c = _read_raw_snapshot(mem_file)
    clear_c1 = ch_col + step_delta
    clear_c2 = ch_col + 2 * step_delta
    t2, b2 = _tile_at(snap_c["level_raw"], start_room, start_row, clear_c2)
    t1, b1 = _tile_at(snap_c["level_raw"], start_room, start_row, clear_c1)
    can_c2 = (
        0 <= clear_c2 < 10
        and not _is_walk_hazard(snap_c["level_raw"], start_room, start_row, clear_c2, t2)
        and not _is_blocking(t2, b2)
        and t2 != 18
    )
    can_c1 = (
        not _is_walk_hazard(snap_c["level_raw"], start_room, start_row, clear_c1, t1)
        and not _is_blocking(t1, b1)
    )
    c1_entry_x = None
    kbd.send_key_name(dir_key, True)
    try:
        ch_dl = time.monotonic() + 1.65
        while time.monotonic() < ch_dl:
            time.sleep(0.02)
            kc = _read_raw_snapshot(mem_file)["kid"]
            if not kc["alive"]:
                return "stopped", "died", waited_s
            if kc["room"] != start_room:
                return "reached", "room_changed", waited_s
            if kc["row"] != start_row:
                return "stopped", "row_changed", waited_s
            if not can_c2 and can_c1 and (
                (step_dir == "R" and kc["x"] >= 58 + ch_col * 14 + 10)
                or (step_dir == "L" and kc["x"] <= 58 + ch_col * 14 + 4)
            ):
                break
            past_c1 = (step_dir == "R" and kc["col"] >= clear_c1) or (step_dir == "L" and kc["col"] <= clear_c1)
            if past_c1:
                if c1_entry_x is None:
                    c1_entry_x = kc["x"]
                if can_c2 and ((step_dir == "R" and kc["col"] >= clear_c2) or (step_dir == "L" and kc["col"] <= clear_c2)):
                    break
                if not can_c2 and can_c1:
                    break
                if not can_c1 and kc["col"] != ch_col:
                    break
    finally:
        kbd.send_key_name(dir_key, False)
    if not can_c2 and can_c1:
        kbd.send_key_name("LEFTSHIFT", True)
        time.sleep(0.24)
        kbd.send_key_name("LEFTSHIFT", False)
    _wait_true_idle(mem_file, 0.35)
    kc_end = _read_raw_snapshot(mem_file)["kid"]
    if not kc_end["alive"]:
        return "stopped", "died", waited_s
    if kc_end["room"] != start_room:
        return "reached", "room_changed", waited_s
    if kc_end["row"] != start_row:
        return "stopped", "row_changed", waited_s
    return "ok", "crossed", waited_s


def _run_safe_corridor(kbd, mem_file, start_room, start_row, dir_str, safe_target, run_stop_dist, timeout_s):
    """Runs along a safe corridor, stopping before chompers, hazards, walls, or ``run_stop_dist``."""
    delta = 1 if dir_str == "R" else -1
    dir_key = _dir_key(dir_str)
    snap = _turn_to(kbd, mem_file, dir_str)
    last_x = snap["kid"]["x"]
    last_move_t = time.monotonic()
    run_start_t = last_move_t
    kbd.send_key_name(dir_key, True)
    try:
        while time.monotonic() - run_start_t < timeout_s:
            time.sleep(0.02)
            snap = _read_raw_snapshot(mem_file)
            k = snap["kid"]
            if not k["alive"]:
                return "stopped", "died"
            if k["room"] != start_room:
                return "reached", "room_changed"
            if k["row"] != start_row:
                return "stopped", "row_changed"
            cur_rt, _ = _tile_at(snap["level_raw"], start_room, start_row, k["col"])
            if cur_rt == 18:
                continue
            if abs(safe_target - k["col"]) <= run_stop_dist:
                break
            nt, nb = _tile_at(snap["level_raw"], start_room, start_row, k["col"] + delta)
            ch2 = k["col"] + 2 * delta
            ch3 = k["col"] + 3 * delta
            if (
                _is_walk_hazard(snap["level_raw"], start_room, start_row, k["col"] + delta, nt)
                or _is_blocking(nt, nb)
                or nt == 18
                or (0 <= ch2 < 10 and _tile_at(snap["level_raw"], start_room, start_row, ch2)[0] == 18)
                or (0 <= ch3 < 10 and _tile_at(snap["level_raw"], start_room, start_row, ch3)[0] == 18)
            ):
                break
            if k["x"] != last_x:
                last_x = k["x"]
                last_move_t = time.monotonic()
            elif time.monotonic() - last_move_t > 0.70:
                break
    finally:
        kbd.send_key_name(dir_key, False)
    _wait_true_idle(mem_file, 0.50)
    return "ok", "stopped"


def _skill_walk_to(kbd, mem_file, target_col, timeout=8.0, fast=False):
    if not (-1 <= target_col <= 10):
        raise ValueError("col must be between -1 and 10")
    snap = _read_raw_snapshot(mem_file)
    kid = snap["kid"]
    start_room = kid["room"]
    start_row = kid["row"]
    if target_col in (-1, 10):
        if kid["sword"] == 2:
            kbd.send_key_name("DOWN", True)
            time.sleep(0.10)
            kbd.send_key_name("DOWN", False)
            sheathe_deadline = time.monotonic() + 0.70
            while time.monotonic() < sheathe_deadline:
                time.sleep(0.03)
                snap = _read_raw_snapshot(mem_file)
                if snap["kid"]["sword"] == 0 and snap["kid"]["action"] == 0:
                    break
            kid = snap["kid"]
            start_room = kid["room"]
            start_row = kid["row"]
        dir_str = "L" if target_col == -1 else "R"
        delta = -1 if target_col == -1 else 1
        dir_key = _dir_key(dir_str)

        # Scan from kid.col through the border and 2 tiles into adjacent room.
        # On normal (non-fast) room-to-room crossings, run up to 2-3 tiles before
        # the border, stop inertia completely, then creep across with _careful_step
        # so momentum never carries Kid onto a loose floor, pit, or spikes.
        safe_target = target_col
        pit_clamped = False
        border_hazard = False
        for c in range(kid["col"] + delta, target_col + 3 * delta, delta):
            tid, bg = _tile_at(snap["level_raw"], start_room, start_row, c)
            if _is_walk_hazard(snap["level_raw"], start_room, start_row, c, tid) and not _is_safe_border_drop(snap["level_raw"], start_room, start_row, c, tid):
                in_cur_or_edge = (delta == -1 and c >= -1) or (delta == 1 and c <= 10)
                if in_cur_or_edge:
                    safe_target = c - delta
                    pit_clamped = True
                else:
                    border_hazard = True
                break
            if _is_blocking(tid, bg):
                break
        if pit_clamped and kid["col"] == safe_target:
            return "stopped", "pit_edge"
        if pit_clamped or not fast or border_hazard:
            run_stop_dist = 3 if (pit_clamped or border_hazard) else 2
            near_chomper = any(
                0 <= kid["col"] + sd * delta < 10
                and _tile_at(snap["level_raw"], start_room, start_row, kid["col"] + sd * delta)[0] == 18
                for sd in (0, 1, 2, 3)
            )
            if abs(safe_target - kid["col"]) > run_stop_dist and not near_chomper:
                rst, rrs = _run_safe_corridor(kbd, mem_file, start_room, start_row, dir_str, safe_target, run_stop_dist, min(float(timeout), 4.0))
                if rst != "ok":
                    return rst, rrs
            step_start = time.monotonic()
            step_timeout = max(float(timeout), 12.0)
            stuck_steps = 0
            while time.monotonic() - step_start < step_timeout:
                snap = _read_raw_snapshot(mem_file)
                k = snap["kid"]
                if not k["alive"]:
                    return "stopped", "died"
                if k["room"] != start_room:
                    return "reached", "room_changed"
                if k["row"] != start_row:
                    return "stopped", "row_changed"
                if pit_clamped and k["col"] == safe_target:
                    return "stopped", "pit_edge"
                step_dir = "R" if safe_target > k["col"] else "L"
                step_delta = 1 if step_dir == "R" else -1
                cur_t, _ = _tile_at(snap["level_raw"], start_room, start_row, k["col"])
                if cur_t == 18:
                    cst, crs, cw = _cross_chomper_tile(kbd, mem_file, start_room, start_row, k["col"], step_dir, on_tile=True)
                    step_start += cw
                    if cst != "ok":
                        return cst, crs
                    continue
                nt, nb = _tile_at(snap["level_raw"], start_room, start_row, k["col"] + step_delta)
                at_tile_edge = _is_at_tile_edge(k, step_dir)
                in_room_next = (step_delta == -1 and k["col"] + step_delta >= -1) or (step_delta == 1 and k["col"] + step_delta <= 10)
                if in_room_next and _is_walk_hazard(snap["level_raw"], start_room, start_row, k["col"] + step_delta, nt) and not _is_safe_border_drop(snap["level_raw"], start_room, start_row, k["col"] + step_delta, nt) and at_tile_edge:
                    return "stopped", "pit_edge"
                if _is_blocking(nt, nb) and at_tile_edge:
                    return "stopped", "wall_blocked"
                if nt == 18:
                    cst, crs, cw = _cross_chomper_tile(kbd, mem_file, start_room, start_row, k["col"] + step_delta, step_dir, on_tile=False)
                    step_start += cw
                    if cst != "ok":
                        return cst, crs
                    ks_post = _read_raw_snapshot(mem_file)
                    kp = ks_post["kid"]
                    if abs(safe_target - kp["col"]) > run_stop_dist + 1 and not any(
                        0 <= kp["col"] + sd * step_delta < 10 and (
                            _tile_at(ks_post["level_raw"], start_room, start_row, kp["col"] + sd * step_delta)[0] == 18
                            or _is_walk_hazard(ks_post["level_raw"], start_room, start_row, kp["col"] + sd * step_delta, _tile_at(ks_post["level_raw"], start_room, start_row, kp["col"] + sd * step_delta)[0])
                        )
                        for sd in (1, 2, 3)
                    ):
                        rst, rrs = _run_safe_corridor(kbd, mem_file, start_room, start_row, step_dir, safe_target, run_stop_dist, 3.0)
                        if rst != "ok":
                            return rst, rrs
                    continue
                _turn_to(kbd, mem_file, step_dir)
                snap_p = _read_raw_snapshot(mem_file)
                prev_x = snap_p["kid"]["x"]
                at_border_flip = k["col"] in (-1, 0, 9, 10)
                if _has_undrunk_potion_near(snap_p["level_raw"], start_room, start_row, snap_p["kid"]["col"]):
                    _tap_step_no_shift(kbd, step_dir, hold_s=0.08)
                elif at_border_flip and (border_hazard or not fast):
                    _careful_step(kbd, step_dir, hold_s=(0.06 if k["col"] in (-1, 10) else 0.08), shift_tail_s=0.14, pre_sleep_s=0.12)
                else:
                    _careful_step(kbd, step_dir)
                if 0 <= k["col"] + 2 * step_delta < 10 and _tile_at(snap["level_raw"], start_room, start_row, k["col"] + 2 * step_delta)[0] == 18:
                    _wait_true_idle(mem_file, 0.55)
                else:
                    time.sleep(0.10)
                after_k = _read_raw_snapshot(mem_file)["kid"]
                if after_k["room"] != start_room:
                    return "reached", "room_changed"
                if after_k["x"] == prev_x:
                    stuck_steps += 1
                    if stuck_steps >= 2:
                        if in_room_next and _is_walk_hazard(snap["level_raw"], start_room, start_row, k["col"] + step_delta, nt):
                            return "stopped", "pit_edge"
                        return "stopped", "wall_blocked"
                else:
                    stuck_steps = 0
            return "timeout", "timeout"

        if kid["action"] != 0 and not (fast and kid["dir"] == dir_str and kid["action"] == 1):
            snap = _wait_true_idle(mem_file, 0.12 if fast else 0.55)
            kid = snap["kid"]
            if not kid["alive"]:
                return "stopped", "died"
            if kid["room"] != start_room:
                return "reached", "room_changed"
            if kid["row"] != start_row:
                return "stopped", "row_changed"
        cross_timeout = min(float(timeout) + 2.0, 8.0)
        ch_adj = kid["col"] + delta
        if 0 <= ch_adj < 10:
            cht, chbg = _tile_at(snap["level_raw"], start_room, start_row, ch_adj)
            if cht == 18 and not _chomper_safe(chbg):
                snap = _wait_chomper_safe(mem_file, start_room, start_row, ch_adj)
                kid = snap["kid"]
                if not kid["alive"]:
                    return "stopped", "died"
        start_t = time.monotonic()
        last_x = kid["x"]
        last_move_t = start_t
        pit_hit = False
        kbd.send_key_name(dir_key, True)
        try:
            while time.monotonic() - start_t < cross_timeout:
                time.sleep(0.02)
                snap = _read_raw_snapshot(mem_file)
                k = snap["kid"]
                if not k["alive"]:
                    return "stopped", "died"
                if k["room"] != start_room:
                    return "reached", "room_changed"
                if k["row"] != start_row:
                    return "stopped", "row_changed"
                nt, _ = _tile_at(snap["level_raw"], start_room, start_row, k["col"] + delta)
                if _is_walk_hazard(snap["level_raw"], start_room, start_row, k["col"] + delta, nt) and not _is_safe_border_drop(snap["level_raw"], start_room, start_row, k["col"] + delta, nt):
                    pit_hit = True
                    break
                ch_next = k["col"] + delta
                ch_two = k["col"] + 2 * delta
                if 0 <= ch_two < 10 and _tile_at(snap["level_raw"], start_room, start_row, ch_two)[0] == 18:
                    ch_t, ch_bg = _tile_at(snap["level_raw"], start_room, start_row, ch_two)
                    if not _chomper_safe(ch_bg, two_away=True):
                        w_t0 = time.monotonic()
                        kbd.send_key_name(dir_key, False)
                        _wait_true_idle(mem_file, 0.35)
                        snap_c = _read_raw_snapshot(mem_file)
                        if not snap_c["kid"]["alive"]:
                            return "stopped", "died"
                        if snap_c["kid"]["col"] != ch_two and snap_c["kid"]["col"] != ch_two - delta:
                            _turn_to(kbd, mem_file, dir_str)
                            _careful_step(kbd, dir_str, hold_s=0.10)
                            _wait_true_idle(mem_file, 0.35)
                        _wait_chomper_safe(mem_file, start_room, start_row, ch_two)
                        start_t += time.monotonic() - w_t0
                        last_move_t = time.monotonic()
                        kbd.send_key_name(dir_key, True)
                        continue
                elif 0 <= ch_next < 10 and _tile_at(snap["level_raw"], start_room, start_row, ch_next)[0] == 18:
                    ch_t, ch_bg = _tile_at(snap["level_raw"], start_room, start_row, ch_next)
                    if not _chomper_safe(ch_bg):
                        w_t0 = time.monotonic()
                        kbd.send_key_name(dir_key, False)
                        _wait_true_idle(mem_file, 0.35)
                        snap_c = _wait_chomper_safe(mem_file, start_room, start_row, ch_next)
                        start_t += time.monotonic() - w_t0
                        if not snap_c["kid"]["alive"]:
                            return "stopped", "died"
                        last_move_t = time.monotonic()
                        kbd.send_key_name(dir_key, True)
                        continue
                now = time.monotonic()
                if abs(k["x"] - last_x) > 0:
                    last_x = k["x"]
                    last_move_t = now
                elif (now - start_t) >= 0.7 and (now - max(last_move_t, start_t + 0.7)) >= 0.6:
                    return "stopped", "wall_blocked"
        finally:
            kbd.send_key_name(dir_key, False)
        if pit_hit:
            _wait_true_idle(mem_file, 0.35)
            return "stopped", "pit_edge"
        return "timeout", "timeout"
    on_loose = (
        0 <= kid["col"] < 10
        and _tile_at(snap["level_raw"], start_room, start_row, kid["col"])[0] == 11
    )
    if kid["action"] != 0 and not on_loose:
        snap = _wait_true_idle(mem_file, 0.20 if fast else 0.45)
        kid = snap["kid"]
        if not kid["alive"]:
            return "stopped", "died"
        if kid["room"] != start_room:
            return "stopped", "room_changed"
        if kid["row"] != start_row:
            return "stopped", "row_changed"
    if kid["col"] == target_col:
        return "reached", "already_at_col"

    start_t = time.monotonic()
    dir_str = "R" if target_col > kid["col"] else "L"
    delta = 1 if dir_str == "R" else -1
    dir_key = _dir_key(dir_str)

    # Pit/spikes inertia guard: scan strictly between kid.col and target_col (inclusive).
    safe_target = target_col
    pit_clamped = False
    pit_col = None
    for c in range(kid["col"] + delta, target_col + delta, delta):
        tid, _ = _tile_at(snap["level_raw"], start_room, start_row, c)
        if _is_walk_hazard(snap["level_raw"], start_room, start_row, c, tid):
            safe_target = c - delta
            pit_clamped = True
            pit_col = c
            break
    if kid["col"] == safe_target:
        return ("stopped", "pit_edge") if pit_clamped else ("reached", "already_at_col")

    if on_loose and not _is_walk_hazard(snap["level_raw"], start_room, start_row, kid["col"] + delta, _tile_at(snap["level_raw"], start_room, start_row, kid["col"] + delta)[0]):
        kbd.send_key_name(dir_key, True)
        try:
            loose_dl = time.monotonic() + min(1.5, timeout)
            while time.monotonic() < loose_dl:
                time.sleep(0.015)
                lk = _read_raw_snapshot(mem_file)["kid"]
                if not lk["alive"]:
                    return "stopped", "died"
                if lk["room"] != start_room:
                    return "stopped", "room_changed"
                if lk["row"] != start_row:
                    return "stopped", "row_changed"
                if lk["col"] == safe_target:
                    break
        finally:
            kbd.send_key_name(dir_key, False)
        _wait_true_idle(mem_file, 0.25)
        after_k = _read_raw_snapshot(mem_file)["kid"]
        if not after_k["alive"]:
            return "stopped", "died"
        if after_k["room"] != start_room:
            return "stopped", "room_changed"
        if after_k["row"] != start_row:
            return "stopped", "row_changed"
        if after_k["col"] == safe_target:
            return ("stopped", "pit_edge") if pit_clamped else ("reached", "reached")

    # Also detect any pit/spikes/loose hazards near safe_target (including adjacent room entry tiles).
    if pit_col is None:
        scan_min = -5 if (fast and safe_target == -1) else (-3 if safe_target == -1 else -1)
        scan_max = 14 if (fast and safe_target == 10) else (12 if safe_target == 10 else 10)
        scan_end = max(scan_min, min(scan_max, safe_target + (5 * delta if (fast and safe_target in (-1, 10)) else 3 * delta)))
        for c in range(kid["col"] + delta, scan_end + delta, delta):
            tid, bg = _tile_at(snap["level_raw"], start_room, start_row, c)
            if _is_walk_hazard(snap["level_raw"], start_room, start_row, c, tid) or (tid == 6 and (c - safe_target) * delta > 0):
                pit_col = c
                break
            if _is_blocking(tid, bg):
                break

    # Run normally on safe corridors; decelerate 3 tiles before hazards or 2 tiles before target (1 tile in fast mode).
    dist = abs(safe_target - kid["col"])
    pit_guard_dist = 2 if (fast and pit_col in (-1, 10)) else 3
    pit_too_close = pit_col is not None and abs(pit_col - kid["col"]) <= pit_guard_dist
    border_run_through = (
        fast
        and safe_target in (-1, 10)
        and pit_col is None
        and _room_links(snap["level_raw"], start_room).get("left" if safe_target == -1 else "right", 0) > 0
    )
    stop_dist = 0 if border_run_through else (3 if (safe_target in (-1, 10) and pit_col is not None) else (1 if (fast and not pit_clamped and (pit_col is None or abs(pit_col - safe_target) >= 3 or pit_col in (-1, 10))) else 2))
    ahead_clear = True
    for step_ahead in (1, 2, 3):
        ac = kid["col"] + step_ahead * delta
        if not (0 <= ac < 10):
            break
        at, ab = _tile_at(snap["level_raw"], start_room, start_row, ac)
        if _is_walk_hazard(snap["level_raw"], start_room, start_row, ac, at) or at == 18 or (step_ahead == 1 and _is_blocking(at, ab)):
            ahead_clear = False
            break
    if dist >= (2 if fast else 3) and not pit_too_close and ahead_clear:
        ch_adj = kid["col"] + delta
        if 0 <= ch_adj < 10:
            cht, chbg = _tile_at(snap["level_raw"], start_room, start_row, ch_adj)
            if cht == 18 and not _chomper_safe(chbg):
                snap = _wait_chomper_safe(mem_file, start_room, start_row, ch_adj)
                if not snap["kid"]["alive"]:
                    return "stopped", "died"
        snap = _turn_to(kbd, mem_file, dir_str)
        last_x = snap["kid"]["x"]
        last_move_t = time.monotonic()
        kbd.send_key_name(dir_key, True)
        try:
            while time.monotonic() - start_t < timeout:
                time.sleep(0.02)
                snap = _read_raw_snapshot(mem_file)
                k = snap["kid"]
                if not k["alive"]:
                    return "stopped", "died"
                if k["room"] != start_room:
                    return "stopped", "room_changed"
                if k["row"] != start_row:
                    return "stopped", "row_changed"
                cur_t, _ = _tile_at(snap["level_raw"], start_room, start_row, k["col"])
                if cur_t == 18:
                    continue
                nxt_t, _ = _tile_at(snap["level_raw"], start_room, start_row, k["col"] + delta)
                if k["col"] == safe_target and (pit_col is None or abs(pit_col - k["col"]) > 3):
                    break
                if abs(safe_target - k["col"]) <= stop_dist and cur_t != 18 and nxt_t != 18:
                    break
                if pit_col is not None and abs(pit_col - k["col"]) <= pit_guard_dist and cur_t != 18:
                    break
                ch_two = k["col"] + 2 * delta
                ch_three = k["col"] + 3 * delta
                if (
                    (0 <= ch_three < 10 and _tile_at(snap["level_raw"], start_room, start_row, ch_three)[0] == 18)
                    or (0 <= ch_two < 10 and _tile_at(snap["level_raw"], start_room, start_row, ch_two)[0] == 18)
                    or (0 <= k["col"] + delta < 10 and nxt_t == 18)
                ):
                    break
                ahead_hazard = False
                for step_ahead in (1, 2, 3):
                    ac = k["col"] + step_ahead * delta
                    if not (0 <= ac < 10):
                        break
                    nt, nb = _tile_at(snap["level_raw"], start_room, start_row, ac)
                    if _is_walk_hazard(snap["level_raw"], start_room, start_row, ac, nt) or (step_ahead == 1 and _is_blocking(nt, nb)):
                        ahead_hazard = True
                        break
                if ahead_hazard:
                    break
                if k["x"] != last_x:
                    last_x = k["x"]
                    last_move_t = time.monotonic()
                elif time.monotonic() - last_move_t > 0.75:
                    return "stopped", "wall_hit"
        finally:
            kbd.send_key_name(dir_key, False)
        _wait_true_idle(mem_file, 0.16 if (fast and (pit_col is None or abs(pit_col - safe_target) >= 6)) else 0.75)

    # Careful step phase to settle precisely on safe_target without stepping into pits/spikes.
    stuck_steps = 0
    while time.monotonic() - start_t < timeout:
        snap = _read_raw_snapshot(mem_file)
        k = snap["kid"]
        if not k["alive"]:
            return "stopped", "died"
        if k["room"] != start_room:
            return "stopped", "room_changed"
        if k["row"] != start_row:
            return "stopped", "row_changed"
        if k["col"] == safe_target:
            cur_tile = _tile_at(snap["level_raw"], start_room, start_row, k["col"])[0]
            if k["action"] != 0 and cur_tile != 11:
                snap = _wait_true_idle(mem_file, 0.45)
                k = snap["kid"]
                if not k["alive"]:
                    return "stopped", "died"
                if k["room"] != start_room:
                    return "stopped", "room_changed"
                if k["row"] != start_row:
                    return "stopped", "row_changed"
                if k["col"] != safe_target:
                    continue
            return ("stopped", "pit_edge") if pit_clamped else ("reached", "reached")

        step_dir = "R" if safe_target > k["col"] else "L"
        step_delta = 1 if step_dir == "R" else -1
        cur_t, _ = _tile_at(snap["level_raw"], start_room, start_row, k["col"])
        if cur_t == 18:
            cst, crs, cw = _cross_chomper_tile(kbd, mem_file, start_room, start_row, k["col"], step_dir, on_tile=True)
            start_t += cw
            if cst != "ok":
                return cst, crs
            continue
        nt, nb = _tile_at(snap["level_raw"], start_room, start_row, k["col"] + step_delta)
        at_tile_edge = _is_at_tile_edge(k, step_dir)
        if _is_walk_hazard(snap["level_raw"], start_room, start_row, k["col"] + step_delta, nt) and at_tile_edge:
            return "stopped", "pit_edge"
        if _is_blocking(nt, nb) and at_tile_edge:
            return "stopped", "wall_hit"

        if nt == 18:
            cst, crs, cw = _cross_chomper_tile(kbd, mem_file, start_room, start_row, k["col"] + step_delta, step_dir, on_tile=False)
            start_t += cw
            if cst != "ok":
                return cst, crs
            continue

        _turn_to(kbd, mem_file, step_dir)
        snap_p = _read_raw_snapshot(mem_file)
        prev_x = snap_p["kid"]["x"]
        fast_shift = (
            not _is_walk_hazard(snap_p["level_raw"], start_room, start_row, snap_p["kid"]["col"] + step_delta, nt)
            and nt != 18
            and not _is_blocking(nt, nb)
        )
        if _has_undrunk_potion_near(snap_p["level_raw"], start_room, start_row, snap_p["kid"]["col"]):
            _tap_step_no_shift(kbd, step_dir, hold_s=0.08)
            time.sleep(0.14)
        elif fast_shift and fast:
            nxt_nxt, _ = _tile_at(snap_p["level_raw"], start_room, start_row, safe_target + step_delta)
            final_haz = (snap_p["kid"]["col"] + step_delta == safe_target) and (_is_walk_hazard(snap_p["level_raw"], start_room, start_row, safe_target + step_delta, nxt_nxt) or safe_target in (-1, 0, 9, 10))
            _careful_step(
                kbd,
                step_dir,
                hold_s=(0.08 if final_haz else (0.09 if safe_target in (-1, 10) else 0.14)),
                shift_tail_s=(0.14 if final_haz else 0.08),
                pre_sleep_s=0.12,
            )
        else:
            _careful_step(kbd, step_dir)
            time.sleep(0.14)
        after_k = _read_raw_snapshot(mem_file)["kid"]
        if after_k["x"] == prev_x:
            stuck_steps += 1
            if stuck_steps >= 2:
                if _is_walk_hazard(snap["level_raw"], start_room, start_row, k["col"] + step_delta, nt):
                    return "stopped", "pit_edge"
                return "stopped", "wall_hit"
        else:
            stuck_steps = 0

    return "timeout", "timeout"


def _skill_step_to_edge(kbd, mem_file, dir_str, timeout=2.5):
    snap = _turn_to(kbd, mem_file, dir_str)
    snap = _wait_true_idle(mem_file, 0.45)
    kid = snap["kid"]
    start_room = kid["room"]
    start_row = kid["row"]
    delta = 1 if dir_str == "R" else -1
    start_t = time.monotonic()
    stuck_steps = 0

    while time.monotonic() - start_t < timeout:
        snap = _read_raw_snapshot(mem_file)
        k = snap["kid"]
        if not k["alive"]:
            return "stopped", "died"
        if k["room"] != start_room:
            return "stopped", "room_changed"
        if k["row"] != start_row:
            return "stopped", "row_changed"

        cur_t, _ = _tile_at(snap["level_raw"], start_room, start_row, k["col"])
        if cur_t in (0, 2):
            return "ok", "pit_edge"

        nt, nb = _tile_at(snap["level_raw"], start_room, start_row, k["col"] + delta)
        x_in_tile = (k["x"] - 58) % 14
        at_edge = (dir_str == "R" and x_in_tile >= 11) or (dir_str == "L" and x_in_tile <= 6)
        if nt in (0, 2, 6) and at_edge:
            return "ok", "pit_edge"
        if _is_blocking(nt, nb) and at_edge:
            return "ok", "wall_or_gate"

        prev_x = k["x"]
        _careful_step(kbd, dir_str, hold_s=0.04, shift_tail_s=0.40)
        after_k = _wait_true_idle(mem_file, 0.45)["kid"]
        if not after_k["alive"]:
            return "stopped", "died"
        if after_k["room"] != start_room:
            return "stopped", "room_changed"
        if after_k["row"] != start_row:
            return "stopped", "row_changed"
        if after_k["x"] == prev_x:
            if nt in (0, 2, 6):
                return "ok", "pit_edge"
            stuck_steps += 1
            if stuck_steps >= 2:
                if _is_blocking(nt, nb):
                    return "ok", "wall_or_gate"
                return "ok", "stopped_at_edge"
        else:
            stuck_steps = 0

    return "timeout", "timeout"


def _skill_climb_ledge(kbd, mem_file, dir_str, retries=2):
    snap = _read_raw_snapshot(mem_file)
    if snap["kid"]["sword"] == 2:
        kbd.send_key_name("DOWN", True)
        time.sleep(0.10)
        kbd.send_key_name("DOWN", False)
        sheathe_deadline = time.monotonic() + 0.70
        while time.monotonic() < sheathe_deadline:
            time.sleep(0.03)
            snap = _read_raw_snapshot(mem_file)
            if snap["kid"]["sword"] == 0 and snap["kid"]["action"] == 0:
                break

    k0 = snap["kid"]
    start_room = k0["room"]
    start_row = k0["row"]
    start_x = k0["x"]
    opp_dir = "L" if dir_str == "R" else "R"

    def _telemetry(climbed, attempts_used, kid_now):
        return {
            "ok": bool(climbed),
            "climbed": bool(climbed),
            "attempts": attempts_used,
            "start_x": start_x,
            "end_x": kid_now["x"],
            "start_row": start_row,
            "end_row": kid_now["row"],
            "room": kid_now["room"],
        }

    if start_row < 0:
        return "failed", "no_climbable_ledge", _telemetry(False, 0, k0)

    if start_row == 0:
        above_room = _room_links(snap["level_raw"], start_room)["up"]
        if not (1 <= above_room <= 24):
            return "failed", "no_climbable_ledge", _telemetry(False, 0, k0)
        above_row = 2
    else:
        above_room = start_room
        above_row = start_row - 1

    links_sr = _room_links(snap["level_raw"], start_room)
    side_room = links_sr.get("left" if dir_str == "L" else "right", 0)
    below_room = links_sr.get("down", 0)
    def _did_climb(s):
        k = s["kid"]
        dr = s.get("drawn_room", k["room"])
        return (dr == start_room and k["room"] == start_room and k["row"] < start_row) or (start_row == 0 and (k["room"] == above_room or dr == above_room)) or (side_room > 0 and (k["room"] == side_room or dr == side_room) and k["row"] < start_row)

    def _did_fall(s):
        if _did_climb(s):
            return False
        k = s["kid"]
        dr = s.get("drawn_room", k["room"])
        if k["row"] > start_row or (below_room > 0 and (dr == below_room or k["room"] == below_room)):
            return True
        return dr != start_room and k["room"] != start_room and dr not in (side_room, above_room)

    best_launch = None
    best_score = (9, 99)
    for c in range(-1, 11):
        ta, ba = _tile_at(snap["level_raw"], above_room, above_row, c)
        ch_a = _tile_char(ta, ba)
        if ta in (0, 2, 12, 20) or ch_a == "G" or _is_blocking(ta, ba):
            continue
        launch_c = c + 1 if dir_str == "L" else c - 1
        if not (0 <= launch_c < 10):
            continue
        t_head, _ = _tile_at(snap["level_raw"], above_room, above_row, launch_c)
        if t_head not in ((0, 11) if start_row == 0 else (0,)):
            continue
        t_floor, b_floor = _tile_at(snap["level_raw"], start_room, start_row, launch_c)
        if not (launch_c == k0["col"] and k0["action"] == 0) and (t_floor in (0, 2) or _is_blocking(t_floor, b_floor)):
            if t_floor == 0 and 0 <= c < 10:
                t_self, b_self = _tile_at(snap["level_raw"], start_room, start_row, c)
                if t_self not in (0, 2) and not _is_blocking(t_self, b_self):
                    launch_c = c
                else:
                    continue
            else:
                continue
        lo, hi = min(k0["col"], launch_c), max(k0["col"], launch_c)
        path_clear = True
        for pc in range(lo, hi + 1):
            if pc == k0["col"]:
                continue
            pt, pb = _tile_at(snap["level_raw"], start_room, start_row, pc)
            if pt in (0, 2) or _is_blocking(pt, pb):
                path_clear = False
                break
        if not path_clear:
            continue
        in_dir = 0 if ((dir_str == "L" and launch_c <= k0["col"]) or (dir_str == "R" and launch_c >= k0["col"])) else 1
        score = (in_dir, abs(launch_c - k0["col"]))
        if score < best_score:
            best_score = score
            best_launch = (launch_c, c)

    if best_launch is None:
        return "failed", "no_climbable_ledge", _telemetry(False, 0, k0)

    best_launch, ledge_c = best_launch
    if k0["col"] != best_launch:
        _skill_walk_to(kbd, mem_file, best_launch, timeout=2.5)
        _wait_settled(mem_file, 0.25)
    for _ in range(3):
        k_pre = _read_raw_snapshot(mem_file)["kid"]
        if not (k_pre["alive"] and k_pre["row"] == start_row):
            break
        if best_launch != ledge_c and k_pre["col"] == ledge_c:
            _turn_to(kbd, mem_file, opp_dir)
            _careful_step(kbd, opp_dir, hold_s=0.08)
            _wait_true_idle(mem_file, 0.70)
            continue
        if k_pre["col"] != best_launch:
            break
        xin_pre = (k_pre["x"] - 58) % 14
        if best_launch == ledge_c:
            nt_opp, _ = _tile_at(snap["level_raw"], start_room, start_row, best_launch + (-1 if opp_dir == "L" else 1))
            hi_lim = 7 if nt_opp in (0, 2) else 9
            lo_lim = 6 if nt_opp in (0, 2) else 4
            if (dir_str == "L" and xin_pre >= hi_lim) or (dir_str == "R" and xin_pre <= lo_lim):
                break
            _turn_to(kbd, mem_file, opp_dir)
            _careful_step(kbd, opp_dir, hold_s=0.08)
            _wait_true_idle(mem_file, 0.70)
        else:
            if (dir_str == "R" and xin_pre >= 9) or (dir_str == "L" and xin_pre <= 3):
                break
            _turn_to(kbd, mem_file, dir_str)
            _careful_step(kbd, dir_str, hold_s=0.08)
            _wait_true_idle(mem_file, 0.70)
            k_chk = _read_raw_snapshot(mem_file)["kid"]
            if k_chk["col"] == ledge_c:
                _turn_to(kbd, mem_file, opp_dir)
                _careful_step(kbd, opp_dir, hold_s=0.05)
                _wait_true_idle(mem_file, 0.70)
                k_pre = _read_raw_snapshot(mem_file)["kid"]
                break

    def _try_up(attempts_used):
        _turn_to(kbd, mem_file, dir_str)
        _wait_true_idle(mem_file, 0.25)
        kbd.send_key_name("UP", True)
        try:
            up_deadline = time.monotonic() + 1.3
            while time.monotonic() < up_deadline:
                time.sleep(0.03)
                s = _read_raw_snapshot(mem_file)
                if not s["kid"]["alive"]:
                    return "died", s
                if _did_climb(s):
                    break
        finally:
            kbd.send_key_name("UP", False)

        climbed = False
        settled_streak = 0
        poll_start = time.monotonic()
        deadline = poll_start + 1.25
        while time.monotonic() < deadline:
            time.sleep(0.03)
            s = _read_raw_snapshot(mem_file)
            k = s["kid"]
            if not k["alive"]:
                return "died", s
            if _did_fall(s):
                return "fell", s
            if _did_climb(s):
                climbed = True
                break
            if k["action"] in (0, 1) and k["fall_y"] == 0 and (time.monotonic() - poll_start) >= 0.35:
                settled_streak += 1
                if settled_streak >= 2:
                    break
            else:
                settled_streak = 0
        if climbed:
            s = _wait_settled(mem_file, 0.55)
            if not s["kid"]["alive"]:
                return "died", s
            if _did_climb(s):
                return "climbed", s
        s_end = _wait_settled(mem_file, 0.35)
        if not s_end["kid"]["alive"]:
            return "died", s_end
        if _did_climb(s_end):
            return "climbed", s_end
        if _did_fall(s_end):
            return "fell", s_end
        return "unchanged", s_end

    if start_row == 0 and best_launch == ledge_c:
        bump_c = best_launch + (1 if dir_str == "L" else -1)
        if 0 <= bump_c < 10 and _tile_at(snap["level_raw"], above_room, above_row, bump_c)[0] == 11:
            bump_dir = "R" if bump_c > best_launch else "L"
            _turn_to(kbd, mem_file, bump_dir)
            for _ in range(2):
                kb = _read_raw_snapshot(mem_file)["kid"]
                xb = (kb["x"] - 58) % 14
                if kb["col"] == best_launch and ((bump_dir == "R" and xb >= 8) or (bump_dir == "L" and xb <= 5)):
                    break
                _careful_step(kbd, bump_dir, hold_s=0.08)
                _wait_settled(mem_file, 0.30)
            kbd.send_key_name("UP", True)
            time.sleep(0.55)
            kbd.send_key_name("UP", False)
            _wait_settled(mem_file, 0.70)
            k_pre = _read_raw_snapshot(mem_file)["kid"]

    attempts = 0
    xin0 = (k_pre["x"] - 58) % 14
    retry_pair = (opp_dir, dir_str) if ((dir_str == "L" and xin0 <= 3) or (dir_str == "R" and xin0 >= 10)) else (dir_str, opp_dir)
    for step_dir in (None, retry_pair[0], retry_pair[1]):
        if step_dir is not None:
            k_cur = _read_raw_snapshot(mem_file)["kid"]
            if best_launch != ledge_c and k_cur["col"] == ledge_c:
                step_dir = opp_dir
            sd = -1 if step_dir == "L" else 1
            next_tid, next_bg = _tile_at(snap["level_raw"], start_room, start_row, k_cur["col"] + sd)
            x_in = (k_cur["x"] - 58) % 14
            near_edge = (step_dir == "R" and x_in >= 10) or (step_dir == "L" and x_in <= 3)
            near_pit = (step_dir == "R" and x_in >= 7) or (step_dir == "L" and x_in <= 6)
            if next_tid in (0, 2) and near_pit:
                continue
            if step_dir == dir_str and (k_cur["col"] == ledge_c or (_is_blocking(next_tid, next_bg) and near_edge)):
                continue
            if best_launch != ledge_c and step_dir == dir_str and k_cur["col"] == best_launch and ((dir_str == "R" and x_in >= 10) or (dir_str == "L" and x_in <= 3)):
                continue
            proj_c = k_cur["col"] + (sd if near_edge else 0)
            if not (best_launch != ledge_c and k_cur["col"] == ledge_c and step_dir == opp_dir):
                if proj_c != best_launch and abs(proj_c - best_launch) >= abs(k_cur["col"] - best_launch):
                    continue
            _turn_to(kbd, mem_file, step_dir)
            _careful_step(kbd, step_dir, hold_s=0.08)
            _wait_true_idle(mem_file, 0.70)
            if best_launch != ledge_c and _read_raw_snapshot(mem_file)["kid"]["col"] == ledge_c:
                _turn_to(kbd, mem_file, opp_dir)
                _careful_step(kbd, opp_dir, hold_s=0.05)
                _wait_true_idle(mem_file, 0.70)
        attempts += 1
        res, snap_now = _try_up(attempts)
        if res == "died":
            return "failed", "died", _telemetry(False, attempts, snap_now["kid"])
        if res == "fell":
            return "failed", "fell", _telemetry(False, attempts, snap_now["kid"])
        if res == "climbed":
            return "ok", "climbed", _telemetry(True, attempts, snap_now["kid"])

    final_s = _wait_settled(mem_file, 0.35)
    if not final_s["kid"]["alive"]:
        return "failed", "died", _telemetry(False, attempts, final_s["kid"])
    if _did_climb(final_s):
        return "ok", "climbed", _telemetry(True, attempts, final_s["kid"])
    if _did_fall(final_s):
        return "failed", "fell", _telemetry(False, attempts, final_s["kid"])
    return "failed", "max_retries", _telemetry(False, attempts, final_s["kid"])


def _skill_safe_hang_drop(kbd, mem_file, dir_str, timeout=5.0):
    snap = _read_raw_snapshot(mem_file)
    if snap["kid"]["sword"] == 2:
        kbd.send_key_name("DOWN", True)
        time.sleep(0.10)
        kbd.send_key_name("DOWN", False)
        sheathe_deadline = time.monotonic() + 0.70
        while time.monotonic() < sheathe_deadline:
            time.sleep(0.03)
            snap = _read_raw_snapshot(mem_file)
            if snap["kid"]["sword"] == 0 and snap["kid"]["action"] == 0:
                break

    k0 = snap["kid"]
    start_room = k0["room"]
    dr0 = snap.get("drawn_room", start_room)
    start_row = k0["row"]
    delta = 1 if dir_str == "R" else -1
    away_dir = "L" if dir_str == "R" else "R"
    if (k0["col"] == -1 and dir_str == "R") or (k0["col"] == 10 and dir_str == "L"):
        tc = 0 if k0["col"] == -1 else 9
        t_pit, _ = _tile_at(snap["level_raw"], dr0, start_row, tc)
        if t_pit == 0 and start_row in (0, 1):
            t_below, b_below = _tile_at(snap["level_raw"], dr0, start_row + 1, tc)
            if t_below not in (0, 2, 11, 20) and not _is_blocking(t_below, b_below):
                _turn_to(kbd, mem_file, dir_str)
                dkey = "RIGHT" if dir_str == "R" else "LEFT"
                kbd.send_key_name(dkey, True)
                time.sleep(0.68)
                kbd.send_key_name(dkey, False)
                snap = _wait_settled(mem_file, 0.85)
                ak = snap["kid"]
                if not ak["alive"]:
                    return "failed", "died"
                if ak["row"] > start_row:
                    return "ok", "dropped"

    cur_tid, _ = _tile_at(snap["level_raw"], start_room, start_row, k0["col"])
    pit_col = k0["col"] if cur_tid == 0 else None
    if pit_col is None:
        scan_cols = range(k0["col"] - 1, -1, -1) if dir_str == "L" else range(k0["col"] + 1, 10)
        for c in scan_cols:
            tid, bg = _tile_at(snap["level_raw"], start_room, start_row, c)
            if tid == 0:
                pit_col = c
                break
            if tid == 2 or _is_blocking(tid, bg):
                break
    if pit_col is None:
        return "failed", "no_pit_on_row"

    start_t = time.monotonic()
    edge_col = pit_col - delta
    if k0["col"] != edge_col and k0["col"] != pit_col:
        _skill_walk_to(kbd, mem_file, edge_col, timeout=min(2.5, timeout))
        _wait_true_idle(mem_file, 0.40)

    # Step carefully all the way to the exact SDLPoP pit edge facing dir_str.
    snap = _turn_to(kbd, mem_file, dir_str)
    snap = _wait_true_idle(mem_file, 0.45)
    for _ in range(5):
        if time.monotonic() - start_t >= timeout:
            break
        k = snap["kid"]
        if not k["alive"]:
            return "failed", "died"
        if k["row"] > start_row or k["room"] != start_room:
            _wait_settled(mem_file, 0.8)
            snap = _read_raw_snapshot(mem_file)
            return ("ok", "dropped") if snap["kid"]["alive"] else ("failed", "died")
        cur_t, _ = _tile_at(snap["level_raw"], start_room, start_row, k["col"])
        if cur_t in (0, 2) or k["col"] == pit_col:
            break
        x_in_tile = (k["x"] - 58) % 14
        if k["col"] == edge_col and (
            (dir_str == "L" and x_in_tile <= 1)
            or (dir_str == "R" and x_in_tile >= 12)
        ):
            break
        prev_x = k["x"]
        _careful_step(kbd, dir_str, hold_s=0.10, shift_tail_s=0.30)
        snap = _wait_true_idle(mem_file, 0.45)
        ak = snap["kid"]
        if ak["x"] == prev_x and ak["col"] == edge_col:
            break

    k = snap["kid"]
    if not k["alive"]:
        return "failed", "died"
    if k["row"] > start_row or k["room"] != start_room:
        _wait_settled(mem_file, 0.8)
        snap = _read_raw_snapshot(mem_file)
        return ("ok", "dropped") if snap["kid"]["alive"] else ("failed", "died")

    for attempt in range(3):
        if time.monotonic() - start_t >= timeout:
            break
        snap = _turn_to(kbd, mem_file, away_dir)
        snap = _wait_true_idle(mem_file, 0.50)
        if snap["kid"]["dir"] != away_dir:
            snap = _turn_to(kbd, mem_file, away_dir)
            snap = _wait_true_idle(mem_file, 0.50)
        k0 = snap["kid"]
        cur_room = k0["room"]
        cur_row = k0["row"]
        start_y = k0["y"]

        hung = False
        climbing = False
        shift_released = False
        unsafe_drop = False
        kbd.send_key_name("LEFTSHIFT", True)
        time.sleep(0.04)
        kbd.send_key_name("DOWN", True)
        try:
            down_released = False
            hang_start = time.monotonic()
            hang_deadline = hang_start + 0.90
            while time.monotonic() < hang_deadline:
                time.sleep(0.02)
                snap = _read_raw_snapshot(mem_file)
                k = snap["kid"]
                if not k["alive"]:
                    return "failed", "died"
                if k["action"] in (1, 2, 3, 6) or k["row"] > cur_row or k["room"] != cur_room:
                    climbing = True
                if not down_released and (climbing or time.monotonic() - hang_start >= 0.55):
                    kbd.send_key_name("DOWN", False)
                    down_released = True
                if k["action"] in (2, 6):
                    hung = True
                    time.sleep(0.10)
                    break
            if hung and start_row == 2:
                snap = _read_raw_snapshot(mem_file)
                k = snap["kid"]
                room_below = k["room"] if k["room"] != start_room else _room_links(snap["level_raw"], start_room)["down"]
                t0, _ = _tile_at(snap["level_raw"], room_below, 0, pit_col)
                t1, bg1 = _tile_at(snap["level_raw"], room_below, 1, pit_col)
                r1_safe = t1 not in (0, 2, 11) and not _is_blocking(t1, bg1)
                gf = snap["guard_full"]
                guard_danger = (
                    gf["alive"]
                    and gf["room"] == room_below
                    and gf["row"] in ((0,) if t0 not in (0, 2, 11) else (0, 1))
                    and snap["have_sword"] == 0
                )
                if (
                    room_below <= 0
                    or t0 in (2, 11)
                    or (t0 == 0 and not r1_safe)
                    or guard_danger
                ):
                    unsafe_drop = True
                    kbd.send_key_name("UP", True)
                    pull_dl = time.monotonic() + 1.8
                    try:
                        while time.monotonic() < pull_dl:
                            time.sleep(0.025)
                            pk = _read_raw_snapshot(mem_file)["kid"]
                            if not pk["alive"]:
                                return "failed", "died"
                            if not shift_released and pk["action"] not in (2, 6):
                                kbd.send_key_name("LEFTSHIFT", False)
                                shift_released = True
                            if pk["room"] == start_room and pk["row"] == start_row and pk["action"] == 0:
                                break
                    finally:
                        kbd.send_key_name("UP", False)
                        if not shift_released:
                            kbd.send_key_name("LEFTSHIFT", False)
                            shift_released = True
        finally:
            kbd.send_key_name("DOWN", False)
            if not shift_released:
                kbd.send_key_name("LEFTSHIFT", False)

        if unsafe_drop:
            snap = _wait_true_idle(mem_file, 0.35)
            return ("failed", "died") if not snap["kid"]["alive"] else ("stopped", "unsafe_drop_aborted")

        snap = _read_raw_snapshot(mem_file)
        k = snap["kid"]
        if not k["alive"]:
            return "failed", "died"

        if hung or climbing or k["row"] > cur_row or k["room"] != cur_room or k["y"] > start_y + 8:
            drop_deadline = time.monotonic() + 2.2
            while time.monotonic() < drop_deadline:
                time.sleep(0.025)
                snap = _read_raw_snapshot(mem_file)
                k = snap["kid"]
                if not k["alive"]:
                    return "failed", "died"
                if (k["row"] > cur_row or k["room"] != cur_room) and k["action"] == 0 and k["fall_y"] == 0:
                    time.sleep(0.08)
                    snap = _read_raw_snapshot(mem_file)
                    return ("ok", "dropped") if snap["kid"]["alive"] else ("failed", "died")

            snap = _wait_settled(mem_file, 0.8)
            k = snap["kid"]
            if not k["alive"]:
                return "failed", "died"
            if k["row"] > cur_row or k["room"] != cur_room:
                return "ok", "dropped"

        # If he only crouched instead of hanging, take at most 1 careful step toward the pit edge and retry.
        _wait_true_idle(mem_file, 0.50)
        if attempt < 2:
            _turn_to(kbd, mem_file, dir_str)
            snap_cur = _wait_true_idle(mem_file, 0.40)
            kc = snap_cur["kid"]
            if kc["alive"] and kc["row"] == start_row and kc["room"] == start_room and kc["col"] == edge_col:
                x_in_tile = (kc["x"] - 58) % 14
                at_lip = (
                    (dir_str == "L" and x_in_tile <= 1)
                    or (dir_str == "R" and x_in_tile >= 12)
                )
                if not at_lip:
                    _careful_step(kbd, dir_str, hold_s=0.10, shift_tail_s=0.30)
                    _wait_true_idle(mem_file, 0.45)

    return "failed", "did_not_drop"


def _midair_grab_and_climb(kbd, mem_file, start_room, start_row, grab_timeout, land_deadline, arc_log=None):
    """Waits during jump/fall for ledge grab (actions 2/6) and holds UP to climb onto the ledge."""
    grab_act = None
    hang_x = None
    grab_deadline = time.monotonic() + grab_timeout
    while time.monotonic() < grab_deadline:
        hang_k = _read_raw_snapshot(mem_file)["kid"]
        if arc_log is not None:
            arc_log.append((hang_k["x"], hang_k["y"], hang_k["action"], hang_k["frame"]))
        if not hang_k["alive"]:
            break
        if hang_k["action"] == 4 and hang_k["fall_y"] >= 30:
            break
        if hang_k["room"] == start_room and hang_k["row"] >= start_row + 2:
            break
        if hang_k["action"] in (2, 6):
            grab_act = hang_k["action"]
            hang_x = hang_k["x"]
            break
        if hang_k["action"] == 0 and hang_k["fall_y"] == 0 and (
            (hang_k["room"] == start_room and hang_k["row"] > start_row) or time.monotonic() >= land_deadline
        ):
            grab_act = 0
            break
        time.sleep(0.02)
    hang_k = _read_raw_snapshot(mem_file)["kid"]
    if hang_k["action"] in (2, 6):
        grab_act = hang_k["action"]
        hang_x = hang_k["x"]
        kbd.send_key_name("UP", True)
        climb_deadline = time.monotonic() + 1.55
        while time.monotonic() < climb_deadline:
            time.sleep(0.03)
            ck = _read_raw_snapshot(mem_file)["kid"]
            if not ck["alive"] or (ck["room"] == start_room and ck["row"] >= start_row + 2) or ck["action"] == 4:
                break
            if ck["action"] == 0 and ck["curr_seq"] == 6563:
                break
            if ck["action"] == 0 and ck["curr_seq"] != 6563 and ck["action"] not in (2, 6) and ck["room"] == start_room and ck["row"] > start_row:
                continue
        kbd.send_key_name("UP", False)
    return grab_act, hang_x


def _skill_running_jump(kbd, mem_file, dir_str, timeout=4.0, fast=False):
    dir_key = _dir_key(dir_str)
    delta = 1 if dir_str == "R" else -1

    snap = _read_raw_snapshot(mem_file)
    if snap["kid"]["sword"] == 2:
        kbd.send_key_name("DOWN", True)
        time.sleep(0.10)
        kbd.send_key_name("DOWN", False)
        sheathe_deadline = time.monotonic() + 0.70
        while time.monotonic() < sheathe_deadline:
            time.sleep(0.03)
            snap = _read_raw_snapshot(mem_file)
            if snap["kid"]["sword"] == 0 and snap["kid"]["action"] == 0:
                break

    if snap["kid"]["action"] != 0 or snap["kid"]["curr_seq"] != 6563:
        snap = _wait_true_idle(mem_file, 0.65)
    k = snap["kid"]
    if not k["alive"]:
        return "failed", "died"
    start_room = k["room"]
    start_row = k["row"]
    start_col = k["col"]
    if start_col < 0 and k["x"] >= 140:
        start_col = min(9, max(0, (k["x"] - 58) // 14))
    rj_init = (start_col, k["x"], k["dir"], k["action"], k["curr_seq"])
    rj_rb = None
    rj_bk = []

    # Find nearest pit (_), loose floor (L=11), close-gate trap plate (b=6), or mirror (M=13) in dir_str.
    pit_col = None
    for d in range(0, 10):
        c = start_col + d * delta
        tid, bg = _tile_at(snap["level_raw"], start_room, start_row, c)
        if tid == 13:
            pit_col = c
            break
        if tid in (0, 11) or (d > 0 and tid == 6):
            if tid == 11 and all(
                0 <= c + kp * delta < 10 and _tile_at(snap["level_raw"], start_room, start_row, c + kp * delta)[0] in (0, 11)
                for kp in (1, 2, 3, 4)
            ):
                continue
            pit_col = c
            break
        if d > 0 and _is_blocking(tid, bg):
            break

    edge_col = None
    pit_w = 0
    pit_is_mirror = False
    if pit_col is not None:
        if pit_col == start_col:
            edge_col = start_col - delta if 0 <= start_col - delta < 10 else start_col
        else:
            edge_col = pit_col - delta
        pit_tid_0 = _tile_at(snap["level_raw"], start_room, start_row, pit_col)[0]
        pit_is_plate = pit_tid_0 == 6
        pit_is_mirror = pit_tid_0 == 13
        for pw in range(1, 6):
            pt_w, _ = _tile_at(snap["level_raw"], start_room, start_row, edge_col + pw * delta)
            if pt_w in (0, 2, 11) or (pit_is_plate and pt_w == 6) or (pit_is_mirror and pt_w == 13):
                pit_w += 1
            else:
                break

    # Full 3-tile runway (4-tile for mirror, or 2-tile short-runway turnrun against wall/boundary).
    short_runway = False
    has_close_plate_ahead = False
    opp_dir = "L" if dir_str == "R" else "R"
    if edge_col is not None:
        lr_rj = snap["level_raw"]
        links_rj = _room_links(lr_rj, start_room)
        for ahead in range(1, 5):
            ac = edge_col + ahead * delta
            if 0 <= ac < 10 and _tile_at(lr_rj, start_room, start_row, ac)[0] == 6:
                has_close_plate_ahead = True
                break
        # Measure max walkable runway behind edge_col (up to 4 tiles for mirror, 3 otherwise).
        max_back = edge_col
        for bstep in range(1, 5 if pit_is_mirror else 4):
            cand = edge_col - bstep * delta
            if not (0 <= cand < 10):
                break
            bt, bbg = _tile_at(lr_rj, start_room, start_row, cand)
            if bt in (0, 2, 11) or _is_blocking(bt, bbg):
                break
            max_back = cand
        wall_behind = (
            (max_back in (0, 9) and links_rj.get("left" if max_back == 0 else "right", 0) == 0)
            or _is_blocking(*_tile_at(lr_rj, start_room, start_row, max_back - delta))
        )
        short_runway = abs(max_back - edge_col) <= 1 and wall_behind
        if short_runway:
            rj_sx = k["x"]
            if k["col"] != edge_col:
                _skill_walk_to(kbd, mem_file, edge_col, timeout=min(2.0, timeout))
                snap = _wait_true_idle(mem_file, 0.45)
                k = snap["kid"]
                if not k["alive"]:
                    return "failed", "died"
                if k["room"] != start_room:
                    return "stopped", "room_changed"
                if k["row"] != start_row:
                    return "stopped", "row_changed"
            snap = _turn_to(kbd, mem_file, dir_str)
            snap = _wait_true_idle(mem_file, 0.45)
            k = snap["kid"]
            prev_lip_x = k["x"]
            for _ in range(8):
                if not k["alive"]:
                    return "failed", "died"
                if k["room"] != start_room or k["row"] != start_row:
                    return "stopped", "room_changed" if k["room"] != start_room else "row_changed"
                _careful_step(kbd, dir_str, hold_s=0.12, shift_tail_s=0.25)
                snap = _wait_true_idle(mem_file, 0.65)
                k = snap["kid"]
                if not k["alive"]:
                    return "failed", "died"
                if k["room"] != start_room or k["row"] != start_row:
                    return "stopped", "room_changed" if k["room"] != start_room else "row_changed"
                if k["action"] == 0 and k["x"] == prev_lip_x and k["col"] == edge_col:
                    break
                prev_lip_x = k["x"]

            rj_lx, rj_lc = k["x"], k["col"]
            grab_act = None
            jump_t0 = time.monotonic()
            kbd.send_key_name("UP", True)
            kbd.send_key_name(dir_key, True)
            try:
                time.sleep(0.22)
                kbd.send_key_name("UP", False)
                kbd.send_key_name("LEFTSHIFT", True)
                kbd.send_key_name(dir_key, False)
                grab_act, _ = _midair_grab_and_climb(
                    kbd, mem_file, start_room, start_row, 1.50 if not fast else 1.25, jump_t0 + 0.65
                )
            finally:
                kbd.release_keys(["UP", "LEFTSHIFT", dir_key])

            _wait_true_idle(mem_file, 1.0)
            final_k = _read_raw_snapshot(mem_file)["kid"]
            if not final_k["alive"]:
                return "failed", "died"
            if final_k["row"] > start_row and final_k["room"] == start_room:
                return "ok", "jumped_dropped_row"
            return "ok", "jumped"

        runway_behind = (k["col"] - edge_col) * (-delta)
        edge_px = 58 + (edge_col + (1 if dir_str == "L" else 0)) * 14
        already_far_on_r2 = (not pit_is_mirror) and (runway_behind == 2) and abs(k["x"] - edge_px) >= (20 if pit_w >= 3 else (14 if fast else 20)) and pit_w <= 3
        rj_rb = (edge_col, pit_w, runway_behind, already_far_on_r2, max_back)
        if runway_behind < (4 if pit_is_mirror else 3) and not already_far_on_r2:
            back_col = max_back
            no_link = (back_col in (0, 9)) and (links_rj.get("left" if back_col == 0 else "right", 0) == 0)
            bt_0, bbg_0 = _tile_at(lr_rj, start_room, start_row, back_col) if back_col in (0, 9) else (0, 0)
            walk_col = back_col if (no_link and not _is_blocking(bt_0, bbg_0)) else (8 if back_col == 9 else (1 if back_col == 0 else back_col))
            if walk_col != k["col"] and not (fast and back_col in (0, 9) and abs(k["x"] - edge_px) >= 10):
                _skill_walk_to(kbd, mem_file, walk_col, timeout=2.0, fast=fast)
                snap = _wait_true_idle(mem_file, 0.25 if fast else 0.55)
                if not snap["kid"]["alive"]:
                    return "failed", "died"
                if snap["kid"]["room"] != start_room:
                    return "stopped", "room_changed"
                if snap["kid"]["row"] != start_row:
                    return "stopped", "row_changed"
            if back_col in (0, 9):
                b_opp = "R" if back_col == 9 else "L"
                bt_0, bbg_0 = _tile_at(lr_rj, start_room, start_row, back_col)
                bt_safe = bt_0 not in (0, 2, 11) and not _is_blocking(bt_0, bbg_0)
                adj_b_col = -1 if back_col == 0 else 10
                adj_bt, adj_bbg = _tile_at(lr_rj, start_room, start_row, adj_b_col)
                adj_safe = (not no_link) and adj_bt not in (0, 2, 11) and not _is_blocking(adj_bt, adj_bbg)
                edge_wall = no_link or _is_blocking(adj_bt, adj_bbg)
                max_rx = (196 if (no_link and not _is_blocking(bt_0, bbg_0)) else 195) if edge_wall else (190 if (bt_safe and adj_safe) else 179)
                min_lx = (58 if (no_link and not _is_blocking(bt_0, bbg_0)) else 60) if edge_wall else (58 if (no_link and not _is_blocking(bt_0, bbg_0)) else (66 if (bt_safe and adj_safe) else 72))
                prev_bx = None
                stuck_b = 0
                _turn_to(kbd, mem_file, b_opp)
                _wait_true_idle(mem_file, 0.45)
                for _ in range(8):
                    k_b = _read_raw_snapshot(mem_file)["kid"]
                    if k_b["room"] != start_room or (b_opp == "R" and k_b["x"] >= max_rx) or (b_opp == "L" and k_b["x"] <= min_lx) or (fast and abs(k_b["x"] - edge_px) >= (42 if pit_is_mirror else 30)):
                        break
                    if prev_bx is not None and k_b["x"] == prev_bx:
                        stuck_b += 1
                        if stuck_b >= 2:
                            break
                    elif prev_bx is not None:
                        stuck_b = 0
                    prev_bx = k_b["x"]
                    rj_bk.append((k_b["col"], k_b["x"], k_b["dir"]))
                    if _has_undrunk_potion_near(lr_rj, start_room, start_row, k_b["col"]):
                        _tap_step_no_shift(kbd, b_opp, hold_s=0.12)
                    else:
                        _careful_step(kbd, b_opp, hold_s=0.12)
                    snap = _wait_true_idle(mem_file, 0.45)
                    if snap["kid"]["room"] != start_room:
                        return "stopped", "room_changed"
        edge_x = 58 + (edge_col + (1 if dir_str == "L" else 0)) * 14
        if not short_runway and not (fast and abs(_read_raw_snapshot(mem_file)["kid"]["x"] - edge_x) >= (42 if pit_is_mirror else 28)):
            far_c = edge_col - 4 * delta
            far_ok = (0 <= far_c < 10)
            if far_ok:
                ft, fbg = _tile_at(snap["level_raw"], start_room, start_row, far_c)
                far_ok = ft not in (0, 2, 11) and not _is_blocking(ft, fbg)
            for _ in range(2):
                k_cur = _read_raw_snapshot(mem_file)["kid"]
                if k_cur["room"] != start_room or abs(k_cur["x"] - edge_x) >= (44 if pit_is_mirror else 32) or not far_ok:
                    break
                if (opp_dir == "R" and k_cur["x"] >= 188) or (opp_dir == "L" and k_cur["x"] <= 68):
                    break
                _turn_to(kbd, mem_file, opp_dir)
                _careful_step(kbd, opp_dir, hold_s=0.10)
                snap_step = _wait_true_idle(mem_file, 0.20 if fast else 0.35)
                if snap_step["kid"]["room"] != start_room:
                    return "stopped", "room_changed"

    if short_runway:
        snap = _turn_to(kbd, mem_file, opp_dir)
        snap = _wait_true_idle(mem_file, 0.20 if fast else 0.40)
    else:
        snap = _turn_to(kbd, mem_file, dir_str)
        if snap["kid"]["action"] != 0 or snap["kid"]["curr_seq"] != 6563:
            snap = _wait_true_idle(mem_file, 0.20 if fast else 0.35)
    if snap["kid"]["room"] != start_room:
        return "stopped", "room_changed"
    if snap["kid"]["row"] != start_row:
        return "stopped", "row_changed"
    rj_sx = snap["kid"]["x"]
    turn_done_x = None
    grab_act = None
    jump_start_t = time.monotonic()
    run_start = jump_start_t

    kbd.send_key_name(dir_key, True)
    try:
        jumped = False
        while time.monotonic() - jump_start_t < timeout:
            time.sleep(0.01)
            snap = _read_raw_snapshot(mem_file)
            k = snap["kid"]
            if not k["alive"]:
                return "failed", "died"
            if k["room"] == start_room and k["row"] > start_row:
                return "ok", "jumped_dropped_row"
            if turn_done_x is None and k["dir"] == dir_str:
                turn_done_x = k["x"]

            run_elapsed = time.monotonic() - run_start
            if edge_col is not None:
                left_lip = 58 + edge_col * 14
                right_lip = 58 + (edge_col + 1) * 14
                if short_runway:
                    launch_ready = (k["dir"] == dir_str) and (
                        (k["room"] != start_room)
                        or (dir_str == "R" and k["x"] >= right_lip + 8)
                        or (dir_str == "L" and k["x"] <= left_lip + 6)
                        or run_elapsed >= 1.5
                    )
                else:
                    lead = 38 if pit_is_mirror else (10 if has_close_plate_ahead else (25 if pit_w >= 4 else 24))
                    frame_ok = (k["frame"] >= 6) if pit_is_mirror else ((k["frame"] in (8, 9, 10, 11)) if pit_w >= 4 else ((k["frame"] >= 6) if has_close_plate_ahead else (k["frame"] >= (6 if pit_w <= 2 else 7))))
                    reached_edge = (
                        (k["room"] != start_room)
                        or (
                            run_elapsed >= 0.25
                            and k["action"] == 1
                            and frame_ok
                            and (
                                (dir_str == "L" and k["x"] <= left_lip + lead)
                                or (dir_str == "R" and k["x"] >= right_lip - lead)
                            )
                        )
                        or (
                            (dir_str == "L" and k["x"] <= left_lip + 2)
                            or (dir_str == "R" and k["x"] >= right_lip - 2)
                        )
                    )
                    launch_ready = reached_edge or run_elapsed >= 2.2
            else:
                launch_ready = run_elapsed >= 0.55

            if launch_ready:
                rj_lx, rj_lc, rj_le, rj_lf = k["x"], k["col"], run_elapsed, k["frame"]
                base_y = k["y"]
                rj_arc = []
                kbd.send_key_name("UP", True)
                up_dl = time.monotonic() + (0.25 if short_runway else 0.90)
                liftoff_x = None
                while time.monotonic() < up_dl:
                    time.sleep(0.02)
                    jk = _read_raw_snapshot(mem_file)["kid"]
                    if pit_w >= 4:
                        rj_arc.append((jk["x"], jk["y"], jk["action"], jk["frame"]))
                    if not jk["alive"] or jk["y"] < base_y - 1 or (not short_runway and 39 <= jk["frame"] <= 44):
                        liftoff_x = jk["x"]
                        break
                    if jk["room"] == start_room and jk["row"] > start_row:
                        break
                kbd.send_key_name("UP", False)
                if short_runway:
                    time.sleep(0.30)
                else:
                    arc_wait = 0.10 if pit_w >= 4 else 0.15
                    if pit_w >= 4:
                        arc_t0 = time.monotonic()
                        while time.monotonic() - arc_t0 < arc_wait:
                            time.sleep(0.03)
                            ak = _read_raw_snapshot(mem_file)["kid"]
                            rj_arc.append((ak["x"], ak["y"], ak["action"], ak["frame"]))
                    else:
                        time.sleep(arc_wait)
                kbd.send_key_name(dir_key, False)
                kbd.send_key_name("LEFTSHIFT", True)
                grab_act, hang_x = _midair_grab_and_climb(
                    kbd,
                    mem_file,
                    start_room,
                    start_row,
                    0.95 if short_runway else (1.05 if pit_w >= 4 else 0.70),
                    jump_start_t + rj_le + 0.25,
                    arc_log=rj_arc if pit_w >= 4 else None,
                )
                kbd.send_key_name("LEFTSHIFT", False)
                jumped = True
                break
        if not jumped:
            return "timeout", "timeout"
    finally:
        kbd.release_keys(["UP", "LEFTSHIFT", dir_key])

    _wait_settled(mem_file, 0.15 if fast else 0.25)
    final_k = _read_raw_snapshot(mem_file)["kid"]
    if final_k["alive"] and final_k["row"] > start_row and (final_k["action"] in (3, 4, 5) or final_k["fall_y"] != 0):
        final_k = _wait_settled(mem_file, 0.65)["kid"]
    if not final_k["alive"]:
        return "failed", "died"
    if final_k["row"] > start_row and final_k["room"] == start_room:
        return "ok", "jumped_dropped_row"
    return "ok", "jumped"


def _skill_standing_jump(kbd, mem_file, dir_str, timeout=4.0, fast=False):
    dir_key = _dir_key(dir_str)
    delta = 1 if dir_str == "R" else -1
    start_t = time.monotonic()

    snap = _read_raw_snapshot(mem_file)
    if snap["kid"]["sword"] == 2:
        kbd.send_key_name("DOWN", True)
        time.sleep(0.10)
        kbd.send_key_name("DOWN", False)
        sheathe_deadline = time.monotonic() + 0.70
        while time.monotonic() < sheathe_deadline:
            time.sleep(0.03)
            snap = _read_raw_snapshot(mem_file)
            if snap["kid"]["sword"] == 0 and snap["kid"]["action"] == 0:
                break

    if snap["kid"]["action"] != 0:
        snap = _wait_true_idle(mem_file, 0.30 if fast else 0.75)
    k = snap["kid"]
    if not k["alive"]:
        return "failed", "died"
    start_room = k["room"]
    start_row = k["row"]

    pit_c = None
    links_sj = _room_links(snap["level_raw"], start_room)
    for d in range(0, 6):
        c = k["col"] + d * delta
        if not (0 <= c < 10):
            if not ((c < 0 and links_sj["left"] > 0 and c >= -3) or (c >= 10 and links_sj["right"] > 0 and c <= 12)):
                break
        tid, bg = _tile_at(snap["level_raw"], start_room, start_row, c)
        if tid in (0, 2) or (d > 0 and tid in (6, 11)):
            pit_c = c
            break
        if d > 0 and _is_blocking(tid, bg):
            break

    pit_tid = None
    narrow_island = False
    is_two_tile = (
        pit_c is not None
        and (-3 <= pit_c + delta <= 12)
        and _tile_at(snap["level_raw"], start_room, start_row, pit_c + delta)[0] in (0, 2, 11)
    )
    if pit_c is not None and pit_c != k["col"]:
        pit_tid = _tile_at(snap["level_raw"], start_room, start_row, pit_c)[0]
        edge_c = pit_c + 1 if dir_str == "L" else pit_c - 1
        if 0 <= edge_c < 10:
            if k["col"] != edge_c:
                walk_status, walk_reason = _skill_walk_to(
                    kbd, mem_file, edge_c, timeout=min(2.0, timeout), fast=fast
                )
                snap = _wait_settled(mem_file, 0.12 if fast else 0.25)
                k = snap["kid"]
                if not k["alive"]:
                    return "failed", "died"
                if k["room"] != start_room or k["row"] != start_row:
                    return "stopped", walk_reason
                if k["col"] != edge_c:
                    return "failed", walk_reason
            land_tid, land_bg = _tile_at(snap["level_raw"], start_room, start_row, pit_c + delta)
            after_tid, _ = _tile_at(snap["level_raw"], start_room, start_row, pit_c + 2 * delta)
            narrow_island = (
                land_tid not in (0, 2, 11)
                and not _is_blocking(land_tid, land_bg)
                and after_tid in (0, 2, 11)
            )
            if narrow_island:
                opp = "R" if dir_str == "L" else "L"
                for _ in range(2):
                    kc = _read_raw_snapshot(mem_file)["kid"]
                    x_lip_ni = kc["x"] - (58 + 14 * edge_c)
                    if kc["col"] != edge_c or not ((dir_str == "L" and 0 <= x_lip_ni < 7) or (dir_str == "R" and 6 < x_lip_ni <= 13)):
                        break
                    _turn_to(kbd, mem_file, opp)
                    _careful_step(kbd, opp, hold_s=0.10)
                    _wait_true_idle(mem_file, 0.35)
            elif pit_tid in (0, 6, 11):
                snap = _turn_to(kbd, mem_file, dir_str)
                if not fast or snap["kid"]["action"] != 0:
                    snap = _wait_true_idle(mem_file, 0.14 if fast else 0.25)
                lip_deadline = time.monotonic() + min(3.2, max(1.0, timeout - (time.monotonic() - start_t)))
                while time.monotonic() < lip_deadline:
                    snap = _read_raw_snapshot(mem_file)
                    k = snap["kid"]
                    if not k["alive"]:
                        return "failed", "died"
                    if k["room"] != start_room:
                        return "stopped", "room_changed"
                    if k["row"] != start_row:
                        return "stopped", "row_changed"
                    if k["col"] != edge_c:
                        break
                    x_lip = k["x"] - (58 + 14 * edge_c)
                    r_lip_stop = 11 if (not is_two_tile and _tile_at(snap["level_raw"], start_room, start_row, pit_c + 2 * delta)[0] == 18) else (22 if is_two_tile else 17)
                    if pit_tid in (6, 11) and not (is_two_tile or (_tile_at(snap["level_raw"], start_room, start_row, pit_c + delta)[0] == 11)):
                        if (dir_str == "L" and x_lip <= 8) or (dir_str == "R" and x_lip >= 10):
                            break
                    elif (dir_str == "L" and x_lip <= (6 if is_two_tile else 9)) or (dir_str == "R" and x_lip >= r_lip_stop):
                        break
                    if (pit_c == -1 and dir_str == "L" and k["x"] <= 66) or (pit_c == 10 and dir_str == "R" and k["x"] >= 188):
                        break
                    prev_x = k["x"]
                    if _has_undrunk_potion_near(snap["level_raw"], start_room, start_row, k["col"]):
                        x_in_tile = (k["x"] - 58) % 14
                        if (dir_str == "R" and x_in_tile >= 11) or (dir_str == "L" and x_in_tile <= 3):
                            break
                        _tap_step_no_shift(kbd, dir_str, hold_s=0.08)
                    else:
                        big_gap = fast and ((dir_str == "L" and x_lip >= 10) or (dir_str == "R" and x_lip <= 8))
                        _careful_step(
                            kbd,
                            dir_str,
                            hold_s=(0.11 if big_gap else 0.08),
                            shift_tail_s=(0.14 if fast else 0.20),
                            pre_sleep_s=0.12,
                        )
                    after_k = _wait_true_idle(mem_file, 0.09 if fast else 0.55)["kid"]
                    if not after_k["alive"]:
                        return "failed", "died"
                    if after_k["room"] != start_room:
                        return "stopped", "room_changed"
                    if after_k["row"] != start_row:
                        return "stopped", "row_changed"
                    if pit_tid in (6, 11) and after_k["col"] != edge_c:
                        break
                    if after_k["x"] == prev_x and after_k["action"] == 0 and after_k["col"] == edge_c:
                        break
            else:
                rem_t = max(0.8, timeout - (time.monotonic() - start_t))
                edge_status, edge_reason = _skill_step_to_edge(
                    kbd, mem_file, dir_str, timeout=min(2.0, rem_t)
                )
                if edge_status == "stopped" and edge_reason in ("died", "room_changed", "row_changed"):
                    return ("failed", "died") if edge_reason == "died" else (edge_status, edge_reason)

    sj_land_tid = _tile_at(snap["level_raw"], start_room, start_row, pit_c + delta)[0] if pit_c is not None and (-3 <= pit_c + delta <= 12) else 1
    sj2_tid, sj2_bg = _tile_at(snap["level_raw"], start_room, start_row, pit_c + 2 * delta) if pit_c is not None and (-3 <= pit_c + 2 * delta <= 12) else (1, 0)
    solid_2tile = is_two_tile and sj2_tid not in (0, 2, 11) and not _is_blocking(sj2_tid, sj2_bg)
    b_loose_2tile = (
        pit_tid == 6
        and sj_land_tid in (0, 2, 11)
        and sj2_tid not in (0, 2, 11)
        and not _is_blocking(sj2_tid, sj2_bg)
    )
    use_midair_grab = (
        pit_c is not None
        and not narrow_island
        and (pit_tid == 0 or (is_two_tile and not b_loose_2tile))
        and sj_land_tid != 11
        and not (fast and solid_2tile)
    )
    snap = _turn_to(kbd, mem_file, dir_str)
    if not fast and snap["kid"]["action"] != 0:
        snap = _wait_true_idle(mem_file, 0.55)
    start_room = snap["kid"]["room"]
    start_row = snap["kid"]["row"]

    # Wait for chomper safe opening if a standing jump can land on a chomper tile.
    land_cols = (
        ((pit_c + 2 * delta, pit_c + 3 * delta) if is_two_tile else (pit_c + delta, pit_c + 2 * delta))
        if pit_c is not None
        else (snap["kid"]["col"] + delta, snap["kid"]["col"] + 2 * delta)
    )
    for lc in land_cols:
        if 0 <= lc < 10 and _tile_at(snap["level_raw"], start_room, start_row, lc)[0] == 18:
            snap = _wait_chomper_safe(mem_file, start_room, start_row, lc)
            if not snap["kid"]["alive"]:
                return "failed", "died"
            ch_dl = time.monotonic() + 1.5
            while time.monotonic() < ch_dl:
                tid_lc, bg_lc = _tile_at(snap["level_raw"], start_room, start_row, lc)
                if tid_lc != 18 or (10 <= (bg_lc & 0x7F) <= 14):
                    break
                time.sleep(0.04)
                snap = _read_raw_snapshot(mem_file)
                if not snap["kid"]["alive"]:
                    return "failed", "died"

    kbd.send_key_name("UP", True)
    kbd.send_key_name(dir_key, True)
    try:
        time.sleep(0.32 if (solid_2tile or b_loose_2tile) else 0.22)
        if use_midair_grab:
            kbd.send_key_name("UP", False)
            kbd.send_key_name(dir_key, False)
            kbd.send_key_name("LEFTSHIFT", True)
            arc_start = time.monotonic()
            _midair_grab_and_climb(
                kbd, mem_file, start_room, start_row, 0.76 if fast else 0.85, arc_start + 0.12
            )
    finally:
        kbd.release_keys(["UP", "LEFTSHIFT", dir_key])

    if sj_land_tid == 11 and not b_loose_2tile:
        _wait_settled(mem_file, 0.45)
    elif _read_raw_snapshot(mem_file)["kid"]["action"] != 0:
        if fast:
            _wait_settled(mem_file, 0.70 if solid_2tile else 0.35)
        else:
            time.sleep(0.15)
            _wait_true_idle(mem_file, 0.95)
    final_k = _read_raw_snapshot(mem_file)["kid"]
    if final_k["alive"] and final_k["row"] > start_row and (final_k["action"] in (3, 4, 5) or final_k["fall_y"] != 0):
        final_k = _wait_settled(mem_file, 0.65)["kid"]
    if not final_k["alive"]:
        return "failed", "died"
    if final_k["room"] != start_room:
        if final_k["room"] not in (links_sj["left"], links_sj["right"], links_sj["up"], links_sj["down"]):
            return "failed", "died"
        return "ok", "jumped_room_changed"
    if final_k["row"] > start_row:
        return "ok", "jumped_dropped_row"
    return "ok", "jumped"


def _skill_fight_guard(kbd, mem_file, max_sec=25.0):
    start_t = time.monotonic()
    init_snap = _read_raw_snapshot(mem_file)
    kid_hp_before = init_snap["hitp_curr"]
    guard_hp_before = init_snap["guardhp_curr"]
    init_guard_x = init_snap["guard_full"]["x"]
    init_guard_col = init_snap["guard_full"]["col"]
    cycles = 0
    stale_cycles = 0
    last_guard_hp = guard_hp_before
    pit_behind_triggered = False

    def _build_telemetry(snap_now, defeated):
        k_now = snap_now["kid"]
        return {
            "ok": bool(defeated),
            "guard_defeated": bool(defeated),
            "kid_alive": bool(k_now["alive"] and snap_now["hitp_curr"] > 0),
            "kid_hp_before": kid_hp_before,
            "kid_hp_after": snap_now["hitp_curr"],
            "guard_hp_before": guard_hp_before,
            "guard_hp_after": snap_now["guardhp_curr"],
            "cycles": cycles,
            "pit_behind_triggered": pit_behind_triggered,
        }

    def _poll_check(snap_now):
        k_now = snap_now["kid"]
        g_now = snap_now["guard_full"]
        is_skel = init_snap["guard_full"].get("charid") == 4 or g_now.get("charid") == 4
        if not k_now["alive"] or snap_now["hitp_curr"] <= 0:
            settle_dl = time.monotonic() + 0.60
            while snap_now["kid"]["alive"] and time.monotonic() < settle_dl:
                time.sleep(0.03)
                snap_now = _read_raw_snapshot(mem_file)
            return "failed", "kid_died", _build_telemetry(snap_now, False)
        if not g_now["alive"] or (snap_now["guardhp_curr"] <= 0 and not is_skel):
            return "ok", "guard_defeated", _build_telemetry(snap_now, True)
        if k_now["room"] != g_now["room"]:
            if is_skel:
                return "ok", "guard_defeated", _build_telemetry(snap_now, True)
            return "stopped", "guard_different_room", _build_telemetry(snap_now, False)
        if k_now["row"] != g_now["row"]:
            if is_skel:
                return "ok", "guard_defeated", _build_telemetry(snap_now, True)
            return "stopped", "guard_different_row", _build_telemetry(snap_now, False)
        if snap_now["have_sword"] == 0:
            return "failed", "no_sword", _build_telemetry(snap_now, False)
        return None

    def _sleep_poll(dur):
        end_t = min(start_t + max_sec, time.monotonic() + dur)
        while time.monotonic() < end_t:
            step = min(0.04, max(0.0, end_t - time.monotonic()))
            if step > 0:
                time.sleep(step)
            snap_now = _read_raw_snapshot(mem_file)
            res = _poll_check(snap_now)
            if res is not None:
                return snap_now, res
        snap_now = _read_raw_snapshot(mem_file)
        return snap_now, _poll_check(snap_now)

    def _pulse(key, hold_s, tail_s=0.0):
        kbd.send_key_name(key, True)
        snap_now, res_now = _sleep_poll(hold_s)
        kbd.send_key_name(key, False)
        if res_now is not None:
            return snap_now, res_now
        if tail_s > 0:
            return _sleep_poll(tail_s)
        return snap_now, None

    def _hazard_info(snap_now, k_now, guard_dir):
        k_col = k_now["col"]
        if not (0 <= k_col < 10):
            k_col = min(9, max(0, (k_now["x"] - 58) // 14))
        fwd_step = -1 if guard_dir == "L" else 1
        front_tid, front_bg = _tile_at(snap_now["level_raw"], k_now["room"], k_now["row"], k_col + fwd_step)
        behind_tid, _ = _tile_at(snap_now["level_raw"], k_now["room"], k_now["row"], k_col - fwd_step)
        front_haz = _is_walk_hazard(snap_now["level_raw"], k_now["room"], k_now["row"], k_col + fwd_step, front_tid) or _is_blocking(front_tid, front_bg)
        x_in_tile = (k_now["x"] - 58) % 14
        at_front_edge = (guard_dir == "L" and x_in_tile <= 5) or (guard_dir == "R" and x_in_tile >= 9)
        pit_behind = behind_tid in (0, 2, 11)
        return front_haz, at_front_edge, pit_behind

    try:
        while time.monotonic() - start_t < max_sec:
            snap = _read_raw_snapshot(mem_file)
            res = _poll_check(snap)
            if res is not None:
                return res

            k = snap["kid"]
            g = snap["guard_full"]
            guard_dir = "L" if g["x"] < k["x"] else "R"
            fwd_key = _dir_key(guard_dir)
            dx = abs(g["x"] - k["x"])
            front_haz, at_front_edge, pit_behind = _hazard_info(snap, k, guard_dir)
            if pit_behind:
                pit_behind_triggered = True

            if k["sword"] == 2 and k["dir"] != guard_dir and dx > 28:
                snap, res = _pulse("DOWN", 0.10, 0.25)
                if res is not None:
                    return res
                k = snap["kid"]
                g = snap["guard_full"]
                guard_dir = "L" if g["x"] < k["x"] else "R"
                fwd_key = _dir_key(guard_dir)
                dx = abs(g["x"] - k["x"])

            if k["sword"] == 0 and k["dir"] != guard_dir:
                _turn_to(kbd, mem_file, guard_dir)
                snap, res = _sleep_poll(0.05)
                if res is not None:
                    return res
                k = snap["kid"]
                g = snap["guard_full"]
                guard_dir = "L" if g["x"] < k["x"] else "R"
                fwd_key = _dir_key(guard_dir)
                dx = abs(g["x"] - k["x"])
                front_haz, at_front_edge, pit_behind = _hazard_info(snap, k, guard_dir)

            def _parry_active_strike(s_cur=None):
                s_now = snap if s_cur is None else s_cur
                if s_now["guard_full"]["frame"] not in (151, 152, 153, 162, 168):
                    return s_now, None
                kbd.send_key_name("UP", True)
                try:
                    end_parry = min(start_t + max_sec, time.monotonic() + 0.50)
                    while time.monotonic() < end_parry:
                        s_now, res_now = _sleep_poll(0.04)
                        if res_now is not None:
                            return s_now, res_now
                        gf_now = s_now["guard_full"]["frame"]
                        if gf_now not in (151, 152, 153, 162, 168) or s_now["kid"]["frame"] == 161:
                            break
                finally:
                    kbd.send_key_name("UP", False)
                return s_now, None

            def _parry_and_strike(parry_hold_s):
                s_now, res_now = _parry_active_strike()
                if res_now is not None:
                    return s_now, res_now
                s_now, res_now = _pulse("UP", parry_hold_s, 0.0)
                if res_now is not None:
                    return s_now, res_now
                s_now, res_now = _parry_active_strike(s_now)
                if res_now is not None:
                    return s_now, res_now
                s_now, res_now = _pulse("LEFTSHIFT", 0.10, 0.0)
                if res_now is not None:
                    return s_now, res_now
                watch_end = min(start_t + max_sec, time.monotonic() + 0.18)
                while time.monotonic() < watch_end:
                    s_now, res_now = _sleep_poll(0.04)
                    if res_now is not None:
                        return s_now, res_now
                    if s_now["guard_full"]["frame"] in (151, 152, 153, 162, 168):
                        return _parry_active_strike(s_now)
                return s_now, None

            cycles += 1
            is_skel = g.get("charid") == 4
            if k["sword"] != 2:
                if dx > 34 or (dx > 28 and g["frame"] == 171):
                    if front_haz and at_front_edge:
                        return "stopped", "pit_in_front", _build_telemetry(snap, False)
                    kbd.send_key_name(fwd_key, True)
                    end_walk = min(start_t + max_sec, time.monotonic() + 0.16)
                    try:
                        while time.monotonic() < end_walk:
                            time.sleep(0.02)
                            snap = _read_raw_snapshot(mem_file)
                            res = _poll_check(snap)
                            if res is not None:
                                return res
                            k_now = snap["kid"]
                            g_now = snap["guard_full"]
                            if k_now["sword"] == 2 or g_now["frame"] != 171 or abs(g_now["x"] - k_now["x"]) <= 34:
                                break
                            fh, afe, _ = _hazard_info(snap, k_now, "L" if g_now["x"] < k_now["x"] else "R")
                            if fh and afe:
                                break
                    finally:
                        kbd.send_key_name(fwd_key, False)
                    snap, res = _sleep_poll(0.16)
                    if res is not None:
                        return res
                    if snap["kid"]["sword"] == 2:
                        continue
                if snap["kid"]["action"] != 0:
                    kbd.release_keys(["LEFT", "RIGHT", "UP", "DOWN", "LEFTSHIFT"])
                    snap = _wait_true_idle(mem_file, 0.35)
                    res = _poll_check(snap)
                    if res is not None:
                        return res
                snap, res = _pulse("LEFTSHIFT", 0.12, 0.10)
                if res is not None:
                    return res
                continue

            if dx > 34:
                if front_haz and at_front_edge:
                    return "stopped", "pit_in_front", _build_telemetry(snap, False)
                kbd.send_key_name(fwd_key, True)
                end_walk = min(start_t + max_sec, time.monotonic() + 0.16)
                try:
                    while time.monotonic() < end_walk:
                        time.sleep(0.02)
                        snap = _read_raw_snapshot(mem_file)
                        res = _poll_check(snap)
                        if res is not None:
                            return res
                        k_now = snap["kid"]
                        g_now = snap["guard_full"]
                        if abs(g_now["x"] - k_now["x"]) <= 28:
                            break
                        fh, afe, _ = _hazard_info(snap, k_now, "L" if g_now["x"] < k_now["x"] else "R")
                        if fh and afe:
                            break
                finally:
                    kbd.send_key_name(fwd_key, False)
                snap, res = _sleep_poll(0.08)
                if res is not None:
                    return res
                continue

            if snap["guardhp_curr"] < last_guard_hp:
                last_guard_hp = snap["guardhp_curr"]
                stale_cycles = 0
            else:
                stale_cycles += 1

            can_step_fwd = (not (front_haz and at_front_edge)) and k["dir"] == guard_dir
            if dx >= 14 and can_step_fwd:
                # Wait until active strike animation finishes so SDLPoP accepts the advance step.
                swing_end = min(start_t + max_sec, time.monotonic() + 0.35)
                while snap["kid"]["frame"] in (151, 152, 153, 154, 155, 156, 157) and time.monotonic() < swing_end:
                    snap, res = _sleep_poll(0.04)
                    if res is not None:
                        return res
                snap, res = _parry_active_strike()
                if res is not None:
                    return res
                if snap["guard_full"]["frame"] not in (151, 152, 153, 162, 168):
                    snap, res = _pulse(fwd_key, 0.14, 0.08)
                    if res is not None:
                        return res
                continue

            if stale_cycles >= (2 if is_skel else 3) and dx >= 10 and can_step_fwd:
                swing_end = min(start_t + max_sec, time.monotonic() + 0.35)
                while snap["kid"]["frame"] in (151, 152, 153, 154, 155, 156, 157) and time.monotonic() < swing_end:
                    snap, res = _sleep_poll(0.04)
                    if res is not None:
                        return res
                snap, res = _parry_active_strike()
                if res is not None:
                    return res
                snap, res = _pulse(fwd_key, 0.14, 0.08)
                if res is not None:
                    return res
                snap, res = _parry_and_strike(0.12)
                if res is not None:
                    return res
                stale_cycles = 0
                last_guard_hp = min(last_guard_hp, snap["guardhp_curr"])
                continue

            if pit_behind and dx > 11 and can_step_fwd:
                snap, res = _pulse(fwd_key, 0.12, 0.08)
                if res is not None:
                    return res

            if is_skel and cycles % 3 == 0 and dx <= 12:
                snap, res = _pulse("LEFTSHIFT", 0.10, 0.24)
                if res is not None:
                    return res
            else:
                snap, res = _parry_and_strike(0.16)
                if res is not None:
                    return res

        final_snap = _read_raw_snapshot(mem_file)
        res = _poll_check(final_snap)
        if res is not None:
            return res
        gf_end = final_snap["guard_full"]
        if gf_end["x"] != init_guard_x or gf_end["col"] != init_guard_col or final_snap["guardhp_curr"] < guard_hp_before:
            return "ok", "guard_pushed", _build_telemetry(final_snap, False)
        return "timeout", "timeout", _build_telemetry(final_snap, False)
    finally:
        kbd.release_keys(["LEFT", "RIGHT", "UP", "DOWN", "LEFTSHIFT"])




def _skill_drink_potion(kbd, mem_file, target_col, timeout=5.0):
    if not (0 <= target_col < 10):
        raise ValueError("col must be between 0 and 9")
    snap = _read_raw_snapshot(mem_file)
    if snap["kid"]["sword"] == 2:
        kbd.send_key_name("DOWN", True)
        time.sleep(0.10)
        kbd.send_key_name("DOWN", False)
        sheathe_deadline = time.monotonic() + 0.70
        while time.monotonic() < sheathe_deadline:
            time.sleep(0.03)
            snap = _read_raw_snapshot(mem_file)
            if snap["kid"]["sword"] == 0 and snap["kid"]["action"] == 0:
                break

    k = snap["kid"]
    start_room = k["room"]
    start_row = k["row"]
    tid, bg = _tile_at(snap["level_raw"], start_room, start_row, target_col)
    if tid != 10 or (bg >> 3) not in (1, 2):
        return "skipped", "not_beneficial"

    align_col = target_col
    face_dir = None
    if k["col"] != target_col:
        lo_c, hi_c = (1, 8) if 1 <= target_col <= 8 else (0, 9)
        cands = sorted(((target_col - 1, "R"), (target_col + 1, "L")), key=lambda x: abs(x[0] - k["col"]))
        for cand_c, fdir in cands:
            if lo_c <= cand_c <= hi_c:
                ct, cbg = _tile_at(snap["level_raw"], start_room, start_row, cand_c)
                if not _is_walk_hazard(snap["level_raw"], start_room, start_row, cand_c, ct) and not _is_blocking(ct, cbg):
                    align_col = cand_c
                    face_dir = fdir
                    break

    if k["col"] != align_col:
        st_w, rsn_w = _skill_walk_to(kbd, mem_file, align_col, timeout=min(float(timeout), 3.0))
        snap = _wait_true_idle(mem_file, 0.45)
        k = snap["kid"]
        if not k["alive"]:
            return "failed", "died"
        if k["room"] != start_room or k["row"] != start_row:
            return "stopped", rsn_w

    def _attempt_drink():
        snap_d = _read_raw_snapshot(mem_file)
        tid_now, bg_now = _tile_at(snap_d["level_raw"], start_room, start_row, target_col)
        if tid_now != 10 or (bg_now >> 3) not in (1, 2):
            return "already"
        if face_dir is not None and snap_d["kid"]["col"] != target_col:
            _turn_to(kbd, mem_file, face_dir)
            _wait_true_idle(mem_file, 0.40)
        hp0, hpm0 = snap_d["hitp_curr"], snap_d["hitp_max"]
        kbd.send_key_name("LEFTSHIFT", True)
        time.sleep(0.15)
        kbd.send_key_name("LEFTSHIFT", False)
        poll_dl = time.monotonic() + 3.0
        while time.monotonic() < poll_dl:
            time.sleep(0.05)
            s_now = _read_raw_snapshot(mem_file)
            tn, bn = _tile_at(s_now["level_raw"], start_room, start_row, target_col)
            if tn != 10 or (bn >> 3) == 0 or s_now["hitp_curr"] > hp0 or s_now["hitp_max"] > hpm0:
                _wait_true_idle(mem_file, 2.2)
                return "drunk"
            if not s_now["kid"]["alive"]:
                return "died"
        return "missed"

    res1 = _attempt_drink()
    if res1 in ("drunk", "already"):
        return "ok", "drunk"
    if res1 == "died":
        return "failed", "died"

    for _ in range(4):
        k_r = _read_raw_snapshot(mem_file)["kid"]
        if k_r["room"] != start_room or k_r["row"] != start_row or k_r["col"] == target_col:
            break
        sdir = "R" if target_col > k_r["col"] else "L"
        _turn_to(kbd, mem_file, sdir)
        _tap_step_no_shift(kbd, sdir, hold_s=0.08)
        _wait_true_idle(mem_file, 0.35)
    if _read_raw_snapshot(mem_file)["kid"]["room"] == start_room:
        res2 = _attempt_drink()
    else:
        res2 = "missed"
    if res2 in ("drunk", "already"):
        return "ok", "drunk"
    if res2 == "died":
        return "failed", "died"
    return "failed", "not_drunk"


def _skill_blind_sprint(kbd, mem_file, dir_str, max_sec=20.0):
    """Runs continuously in ``dir_str`` across corridors, chasms, and open gates without stopping."""
    delta = 1 if dir_str == "R" else -1
    dir_key = _dir_key(dir_str)
    t0 = time.monotonic()

    snap = _read_raw_snapshot(mem_file)
    if snap["kid"]["sword"] == 2:
        kbd.send_key_name("DOWN", True)
        time.sleep(0.10)
        kbd.send_key_name("DOWN", False)
        sheathe_dl = time.monotonic() + 0.70
        while time.monotonic() < sheathe_dl:
            time.sleep(0.03)
            snap = _read_raw_snapshot(mem_file)
            if snap["kid"]["sword"] == 0 and snap["kid"]["action"] == 0:
                break

    snap = _turn_to(kbd, mem_file, dir_str)
    k = snap["kid"]
    if not k["alive"]:
        return "failed", "died"
    start_row = k["row"]
    last_x = k["x"]
    last_rm = k["room"]
    last_move_t = time.monotonic()
    jump_cd_until = 0.0
    chomp_cd_until = 0.0
    saw_open_gate = False

    kbd.send_key_name(dir_key, True)
    try:
        while time.monotonic() - t0 < max_sec:
            time.sleep(0.015)
            snap = _read_raw_snapshot(mem_file)
            k = snap["kid"]
            lr = snap["level_raw"]
            now = time.monotonic()
            if not k["alive"]:
                return "failed", "died"
            if k["row"] != start_row and (k["action"] == 0 or k["row"] >= start_row + 2 or k["action"] == 4):
                kbd.send_key_name(dir_key, False)
                if k["action"] in (3, 4) or k["fall_y"] != 0:
                    _wait_settled(mem_file, 0.65)
                if not _read_raw_snapshot(mem_file)["kid"]["alive"]:
                    return "failed", "died"
                return "ok", "dropped_row"

            g = snap["guard_full"]
            if (
                g["alive"]
                and snap["guardhp_curr"] > 0
                and g["room"] == k["room"]
                and g["row"] == k["row"]
                and ((dir_str == "R" and -8 <= g["x"] - k["x"] <= 95) or (dir_str == "L" and -8 <= k["x"] - g["x"] <= 95))
            ):
                kbd.send_key_name(dir_key, False)
                _wait_true_idle(mem_file, 0.25)
                return "stopped", "guard_ahead"

            cur_t, cur_bg = _tile_at(lr, k["room"], k["row"], k["col"])
            prev_t, prev_bg = _tile_at(lr, k["room"], k["row"], k["col"] - delta)
            if (cur_t == 4 and cur_bg > 0) or (prev_t == 4 and prev_bg > 0):
                saw_open_gate = True
            if saw_open_gate and prev_t == 4 and prev_bg > 0 and cur_t not in (0, 2, 4, 11):
                kbd.send_key_name(dir_key, False)
                _wait_true_idle(mem_file, 0.25)
                return "ok", "passed_gate"
            if cur_t in (16, 17) and cur_bg > 0:
                kbd.send_key_name(dir_key, False)
                _wait_true_idle(mem_file, 0.25)
                return "ok", "passed_gate"

            if k["x"] != last_x or k["room"] != last_rm:
                last_x = k["x"]
                last_rm = k["room"]
                last_move_t = now
            elif now - last_move_t >= 0.55:
                return "stopped", "wall_or_closed_gate"

            if k["action"] == 1 and 1 <= k["frame"] <= 15 and now >= jump_cd_until:
                for d in (1, 2, 3):
                    c = k["col"] + d * delta
                    tid, bg = _tile_at(lr, k["room"], start_row, c)
                    if _is_blocking(tid, bg):
                        break
                    if tid == 18:
                        if d <= 2 and now >= chomp_cd_until:
                            kbd.send_key_name(dir_key, False)
                            _wait_true_idle(mem_file, 0.45)
                            _wait_chomper_safe(mem_file, k["room"], start_row, c)
                            kbd.send_key_name(dir_key, True)
                            chomp_cd_until = time.monotonic() + 1.1
                            last_move_t = time.monotonic()
                        break
                    if tid in (0, 2, 11):
                        if tid == 11 and all(
                            0 <= c + kp * delta < 10 and _tile_at(lr, k["room"], start_row, c + kp * delta)[0] in (0, 11)
                            for kp in (1, 2, 3, 4)
                        ):
                            continue
                        edge_col = c - delta
                        pit_w = 0
                        for pw in range(1, 6):
                            pt_w, _ = _tile_at(lr, k["room"], start_row, edge_col + pw * delta)
                            if pt_w in (0, 2, 11):
                                pit_w += 1
                            else:
                                break
                        lip_x = (58 + edge_col * 14) if dir_str == "L" else (58 + (edge_col + 1) * 14)
                        dist_px = (k["x"] - lip_x) if dir_str == "L" else (lip_x - k["x"])
                        if pit_w >= 4:
                            kbd.send_key_name(dir_key, False)
                            _wait_true_idle(mem_file, 0.35)
                            return "stopped", "pit_edge"
                        if pit_w == 3:
                            trig = (dist_px <= 31 and 7 <= k["frame"] <= 14) or dist_px <= 4
                        else:
                            trig = (dist_px <= 25 and k["frame"] >= 6) or dist_px <= 4
                        if trig:
                            jump_rm = k["room"]
                            bs_tx, bs_tf, bs_dpx = k["x"], k["frame"], dist_px
                            kbd.send_key_name("UP", True)
                            up_dl = time.monotonic() + 0.36
                            jk = k
                            while time.monotonic() < up_dl:
                                time.sleep(0.015)
                                jk = _read_raw_snapshot(mem_file)["kid"]
                                if not jk["alive"] or jk["frame"] >= 34 or jk["action"] != 1:
                                    break
                            if not jk["alive"]:
                                return "failed", "died"
                            if pit_w >= 4:
                                lift_dl = time.monotonic() + 0.38
                                while time.monotonic() < lift_dl:
                                    if jk["frame"] >= 39 or jk["action"] != 1 or not jk["alive"]:
                                        break
                                    time.sleep(0.015)
                                    jk = _read_raw_snapshot(mem_file)["kid"]
                                kbd.send_key_name("UP", False)
                                kbd.send_key_name(dir_key, False)
                                kbd.send_key_name("LEFTSHIFT", True)
                                grab_act, hang_x = _midair_grab_and_climb(kbd, mem_file, jump_rm, start_row, 1.35, time.monotonic() + 0.35)
                                kbd.send_key_name("LEFTSHIFT", False)
                                ck = _read_raw_snapshot(mem_file)["kid"]
                                if not ck["alive"]:
                                    return "failed", "died"
                                if ck["row"] > start_row:
                                    return "ok", "dropped_row"
                                kbd.send_key_name(dir_key, True)
                                last_x = ck["x"]
                                last_rm = ck["room"]
                                last_move_t = time.monotonic()
                                jump_cd_until = last_move_t + 0.30
                            else:
                                kbd.send_key_name("UP", False)
                                land_dl = time.monotonic() + 1.25
                                started_jump = jk["frame"] >= 34
                                while time.monotonic() < land_dl:
                                    time.sleep(0.015)
                                    lk = _read_raw_snapshot(mem_file)["kid"]
                                    if not lk["alive"]:
                                        return "failed", "died"
                                    if lk["row"] > start_row and (lk["action"] == 0 or lk["row"] >= start_row + 2 or lk["action"] == 4):
                                        return "ok", "dropped_row"
                                    if lk["frame"] >= 34:
                                        started_jump = True
                                    if started_jump and ((lk["action"] == 1 and 1 <= lk["frame"] <= 15) or lk["action"] == 0):
                                        break
                                lk = _read_raw_snapshot(mem_file)["kid"]
                                last_x = lk["x"]
                                last_rm = lk["room"]
                                last_move_t = time.monotonic()
                                jump_cd_until = last_move_t + 0.25
                        break
    finally:
        kbd.release_keys(["UP", "LEFTSHIFT", dir_key])
    return "timeout", "timeout"


def execute_skill(kbd, body):
    skill = body.get("skill")
    if not isinstance(skill, str) or not skill.strip():
        raise ValueError("skill must be a non-empty string")
    skill = skill.strip()

    pid = _get_prince_pid()
    t0 = time.monotonic()
    telemetry = None
    with kbd._lock:
        try:
            with open("/proc/%d/mem" % pid, "rb") as mem_file:
                before = _format_state(pid, _read_raw_snapshot(mem_file))
                if skill == "walk_to":
                    if "col" not in body:
                        raise ValueError("walk_to requires 'col'")
                    col = int(body["col"])
                    timeout = float(body.get("timeout", 8.0))
                    fast = bool(body.get("fast", False))
                    status, reason = _skill_walk_to(kbd, mem_file, col, timeout=timeout, fast=fast)
                elif skill == "step_to_edge":
                    dir_str = str(body.get("dir", "")).upper()
                    if dir_str not in ("L", "R"):
                        raise ValueError("step_to_edge requires dir 'L' or 'R'")
                    timeout = float(body.get("timeout", 2.5))
                    status, reason = _skill_step_to_edge(kbd, mem_file, dir_str, timeout=timeout)
                elif skill == "climb_ledge":
                    dir_str = str(body.get("dir", "")).upper()
                    if dir_str not in ("L", "R"):
                        raise ValueError("climb_ledge requires dir 'L' or 'R'")
                    retries = int(body.get("retries", 3))
                    status, reason, telemetry = _skill_climb_ledge(kbd, mem_file, dir_str, retries=retries)
                elif skill == "safe_hang_drop":
                    dir_str = str(body.get("dir", "")).upper()
                    if dir_str not in ("L", "R"):
                        raise ValueError("safe_hang_drop requires dir 'L' or 'R'")
                    timeout = float(body.get("timeout", 5.0))
                    status, reason = _skill_safe_hang_drop(kbd, mem_file, dir_str, timeout=timeout)
                elif skill == "running_jump":
                    dir_str = str(body.get("dir", "")).upper()
                    if dir_str not in ("L", "R"):
                        raise ValueError("running_jump requires dir 'L' or 'R'")
                    timeout = float(body.get("timeout", 4.0))
                    fast = bool(body.get("fast", False))
                    status, reason = _skill_running_jump(kbd, mem_file, dir_str, timeout=timeout, fast=fast)
                elif skill == "standing_jump":
                    dir_str = str(body.get("dir", "")).upper()
                    if dir_str not in ("L", "R"):
                        raise ValueError("standing_jump requires dir 'L' or 'R'")
                    timeout = float(body.get("timeout", 4.0))
                    fast = bool(body.get("fast", False))
                    status, reason = _skill_standing_jump(kbd, mem_file, dir_str, timeout=timeout, fast=fast)
                elif skill == "drink_potion":
                    if "col" not in body:
                        raise ValueError("drink_potion requires 'col'")
                    col = int(body["col"])
                    timeout = float(body.get("timeout", 5.0))
                    status, reason = _skill_drink_potion(kbd, mem_file, col, timeout=timeout)
                elif skill == "fight_guard":
                    max_sec = float(body.get("max_sec", 25.0))
                    status, reason, telemetry = _skill_fight_guard(kbd, mem_file, max_sec=max_sec)
                elif skill == "blind_sprint":
                    dir_str = str(body.get("dir", "")).upper()
                    if dir_str not in ("L", "R"):
                        raise ValueError("blind_sprint requires dir 'L' or 'R'")
                    max_sec = float(body.get("max_sec", 20.0))
                    status, reason = _skill_blind_sprint(kbd, mem_file, dir_str, max_sec=max_sec)
                else:
                    raise ValueError("unknown skill: %r" % (skill,))
                after = _format_state(pid, _read_raw_snapshot(mem_file))
        finally:
            kbd.release_keys(["LEFT", "RIGHT", "UP", "DOWN", "LEFTSHIFT"])

    resp = {
        "ok": True,
        "skill": skill,
        "status": status,
        "reason": reason,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "before": {
            "room": before["drawn_room"],
            "col": before["kid"]["col"],
            "row": before["kid"]["row"],
            "x": before["kid"]["x"],
            "hitp_curr": before["hitp_curr"],
            "guardhp_curr": before["guardhp_curr"],
        },
        "state": after,
    }
    if telemetry is not None:
        resp["telemetry"] = telemetry
        for key, val in telemetry.items():
            if key != "ok":
                resp[key] = val
    return resp


_kbd = None
_snap_lock = threading.Lock()


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class BridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))
        sys.stderr.flush()

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1024 * 1024:
            raise ValueError("invalid Content-Length")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"ok": True})
            return
        if self.path == "/state":
            try:
                state = read_sdlpop_state()
                self._send_json(200, state)
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return
        if self.path == "/frame":
            try:
                with _snap_lock:
                    data = subprocess.check_output([SNAP_BIN], timeout=5)
                self.send_response(200)
                self.send_header("Content-Type", "image/x-portable-pixmap")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if self.path == "/events":
            try:
                body = self._read_json()
                count = _kbd.execute_events(body.get("events"))
                self._send_json(200, {"ok": True, "events_executed": count})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        if self.path == "/macro":
            try:
                body = self._read_json()
                name = body.get("name")
                if name not in MACROS:
                    self._send_json(400, {"ok": False, "error": "unknown macro: %r" % (name,)})
                    return
                count = _kbd.execute_events(MACROS[name])
                self._send_json(200, {"ok": True, "macro": name, "events_executed": count})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        if self.path == "/skill":
            try:
                body = self._read_json()
                result = execute_skill(_kbd, body)
                self._send_json(200, result)
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        self._send_json(404, {"ok": False, "error": "not found"})


def main():
    global _kbd
    _kbd = VirtualKeyboard()
    server = ReusableThreadingHTTPServer((HOST, PORT), BridgeHandler)

    def shutdown_handler(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown_handler)
    signal.signal(signal.SIGINT, shutdown_handler)

    sys.stderr.write("pi_bridge listening on %s:%d\n" % (HOST, PORT))
    sys.stderr.flush()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        _kbd.close()


if __name__ == "__main__":
    main()
