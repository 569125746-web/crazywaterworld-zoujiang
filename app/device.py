"""Thin ADB transport for MuMu. Only screenshots and ordinary touch events."""

from __future__ import annotations

import io
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_ADB = Path(r"C:\Program Files\Netease\MuMu\nx_device\15.0\shell\adb.exe")
DEFAULT_SERIAL = "127.0.0.1:16384"
FIRE_SOURCE = (965, 1660)
FREEZE_SOURCE = (965, 1838)
FIRE_DROP_X = (211, 380, 548, 718, 889)


class Device:
    def __init__(self, adb: Path = DEFAULT_ADB, serial: str = DEFAULT_SERIAL):
        self.adb = Path(adb)
        self.serial = serial
        if not self.adb.exists():
            raise FileNotFoundError(f"adb.exe not found: {self.adb}")

    def _run(self, *args: str, timeout: float = 8.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(self.adb), "-s", self.serial, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )

    def capture_png(self) -> tuple[bytes, float]:
        last_error = ""
        for attempt in range(3):
            started = time.perf_counter()
            try:
                proc = self._run("exec-out", "screencap", "-p", timeout=6.0)
            except subprocess.TimeoutExpired:
                last_error = "timeout"
                time.sleep(0.2)
                continue
            elapsed = time.perf_counter() - started
            if proc.returncode == 0 and proc.stdout.startswith(b"\x89PNG"):
                return proc.stdout, elapsed
            last_error = (
                f"rc={proc.returncode}: "
                f"{proc.stderr.decode(errors='ignore')[:200]}"
            )
            time.sleep(0.2)
        raise RuntimeError(f"MuMu screenshot failed after retries: {last_error}")

    def capture_rgb(self) -> tuple[np.ndarray, float]:
        # Raw screencap is ~2.4x faster than PNG on MuMu and avoids a second
        # shell/pull round trip. Layout: width, height, format, colorspace,
        # followed by width*height*4 RGBA bytes.
        last_error = ""
        for attempt in range(3):
            started = time.perf_counter()
            try:
                proc = self._run("exec-out", "screencap", timeout=6.0)
            except subprocess.TimeoutExpired:
                last_error = "timeout"
                time.sleep(0.2)
                continue
            elapsed = time.perf_counter() - started
            blob = proc.stdout
            if proc.returncode == 0 and len(blob) >= 16:
                width, height, _pixel_format = struct.unpack("<III", blob[:12])
                if (width, height) == (1080, 1920) and len(blob) >= 16 + width * height * 4:
                    rgba = np.frombuffer(
                        blob, dtype=np.uint8, offset=16, count=width * height * 4
                    )
                    rgba = rgba.reshape(height, width, 4)
                    return np.ascontiguousarray(rgba[:, :, :3]), elapsed
                last_error = (
                    f"unexpected raw screenshot {width}x{height}, {len(blob)} bytes"
                )
            else:
                last_error = (
                    f"rc={proc.returncode}: "
                    f"{proc.stderr.decode(errors='ignore')[:200]}"
                )
            time.sleep(0.2)
        raise RuntimeError(f"MuMu raw screenshot failed after retries: {last_error}")

    def tap(self, x: int, y: int) -> float:
        started = time.perf_counter()
        proc = self._run("shell", "input", "tap", str(x), str(y), timeout=4.0)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode(errors="ignore")[:200])
        return time.perf_counter() - started

    def swipe(
        self, from_x: int, from_y: int, to_x: int, to_y: int, duration_ms: int = 350
    ) -> float:
        started = time.perf_counter()
        proc = self._run(
            "shell",
            "input",
            "swipe",
            str(int(from_x)),
            str(int(from_y)),
            str(int(to_x)),
            str(int(to_y)),
            str(int(duration_ms)),
            timeout=5.0,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode(errors="ignore")[:200])
        return time.perf_counter() - started

    def back_to_lobby(self) -> None:
        self.tap(65, 1790)

    def enter_or_continue(self) -> None:
        self.tap(540, 1565)

    def use_fire(self, column: int) -> float:
        """Drag the fire talisman onto one board column (0-based)."""
        return self.swipe(
            FIRE_SOURCE[0],
            FIRE_SOURCE[1],
            FIRE_DROP_X[column],
            260,
            650,
        )

    def use_freeze(self) -> float:
        """Drag the freeze talisman onto the battlefield."""
        return self.swipe(
            FREEZE_SOURCE[0],
            FREEZE_SOURCE[1],
            540,
            900,
            600,
        )
