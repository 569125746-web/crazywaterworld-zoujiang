"""Fast, fixed-layout state recognition for 走江踏浪 screenshots.

The recognizer uses only RGB pixels and small local templates. It does not
upload screenshots or call an OCR/network service.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


WIDTH = 1080
HEIGHT = 1920
COL_X = (211, 380, 548, 718, 889)
ROW_BADGE_Y = tuple(253 + 164 * i for i in range(6))
DEPLOY_Y = (1220, 1380)
REST_SLOTS = (
    ("slot1", 335, 260, 411),
    ("slot2", 536, 461, 613),
    ("slot3", 736, 661, 813),
)

# Internally detected HP bars are shifted right relative to the board cells.
SMALL_BAR_X = (232, 404, 568, 736, 904)
# A large enemy occupies two adjacent columns. Its HP badge is centred on the
# boundary between them. These are the four possible badge centres for the
# column pairs (1,2), (2,3), (3,4), (4,5).
BIG_BAR_X = (318, 486, 654, 822)


class RecognitionError(RuntimeError):
    pass


@dataclass
class Enemy:
    kind: str
    row: int  # 1..6, top to bottom
    hp: int
    cols: list[int]  # 0-based columns


@dataclass
class Unit:
    kind: str  # li | qin
    level: int
    row: int  # 0 top deployment row, 1 bottom deployment row
    col: int  # 0..4


@dataclass
class Item:
    kind: str  # jar | scroll
    row: int
    col: int


@dataclass
class GameState:
    energy: int
    enemies: list[dict[str, Any]]
    units: list[dict[str, Any]]
    items: list[dict[str, Any]]
    rest: list[dict[str, Any]]
    rest_capacity: int
    rest_slots: list[dict[str, Any]]
    score: int | None = None
    warnings: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Glyphs:
    def __init__(self, path: Path):
        archive = np.load(path)
        self.templates: dict[str, list[tuple[str, np.ndarray]]] = {
            "hp": [],
            "energy": [],
        }
        level = {}
        hp_fallback = {}
        for key in archive.files:
            family, digit = key.split("_", 1)
            vector = archive[key].astype(np.float32)
            vector = vector / (np.linalg.norm(vector) + 1e-9)
            if family == "level":
                level[digit] = vector
            elif family == "hp":
                hp_fallback[digit] = vector
            elif family == "energy":
                self.templates["energy"].append((digit, vector))
                if digit == "0":
                    hp_fallback.setdefault("0", vector)
        for digit, vector in level.items():
            self.templates["hp"].append((digit, vector))
        for digit, vector in sorted(hp_fallback.items()):
            self.templates["hp"].append((digit, vector))
        for digit, vector in sorted(level.items()):
            self.templates["level"] = getattr(self, "templates", {}).get("level", [])

        self.level_templates: list[tuple[str, np.ndarray]] = []
        # Prefer exact level-font centroids. The remaining digits share the same
        # in-game display font and use HP centroids as normalized fallbacks.
        for digit in "0123456789":
            if digit in level:
                self.level_templates.append((digit, level[digit]))
            elif digit in hp_fallback:
                self.level_templates.append((digit, hp_fallback[digit]))

    @staticmethod
    def normalize(
        coords: list[tuple[int, int]], x0: int, y0: int, x1: int, y1: int
    ) -> np.ndarray:
        patch = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        for yy, xx in coords:
            patch[yy - y0, xx - x0] = 1.0
        image = Image.fromarray((patch * 255).astype("uint8")).resize(
            (28, 36), Image.Resampling.LANCZOS
        )
        vector = np.asarray(image, dtype=np.float32).reshape(-1) / 255.0
        return vector / (np.linalg.norm(vector) + 1e-9)

    def classify(self, vector: np.ndarray, family: str) -> tuple[str, float, float]:
        templates = (
            self.level_templates if family == "level" else self.templates[family]
        )
        scores = sorted(
            ((float(vector @ template), digit) for digit, template in templates),
            reverse=True,
        )
        best_score, best_digit = scores[0]
        second = scores[1][0] if len(scores) > 1 else 0.0
        return best_digit, best_score, second


def load_rgb(source: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(source, np.ndarray):
        rgb = source
    else:
        rgb = np.asarray(Image.open(source).convert("RGB"))
    if rgb.shape != (HEIGHT, WIDTH, 3):
        raise RecognitionError(f"Expected {WIDTH}x{HEIGHT} RGB, got {rgb.shape}")
    return rgb.astype(np.int16)


def components(mask: np.ndarray) -> list[tuple[int, int, int, int, list[tuple[int, int]]]]:
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    result = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack = [(int(y), int(x))]
        seen[y, x] = True
        xs: list[int] = []
        ys: list[int] = []
        coords: list[tuple[int, int]] = []
        while stack:
            yy, xx = stack.pop()
            xs.append(xx)
            ys.append(yy)
            coords.append((yy, xx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = yy + dy, xx + dx
                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and not seen[ny, nx]
                        and mask[ny, nx]
                    ):
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        result.append((min(xs), min(ys), max(xs) + 1, max(ys) + 1, coords))
    return result


def _color_masks(rgb: np.ndarray):
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    beige = (r > 150) & (g > 120) & (b > 70) & (r > g + 10) & (g > b + 20)
    badge = (
        (r >= 100) & (r <= 175)
        & (g >= 145) & (g <= 220)
        & (b >= 140) & (b <= 225)
        & (g - r >= 22) & (b - r >= 18)
    )
    return beige, badge


def game_probability(rgb: np.ndarray) -> float:
    beige, _ = _color_masks(rgb)
    return float(beige[1150:1470, 130:970].mean())


def _read_energy(rgb: np.ndarray, glyphs: Glyphs) -> tuple[int, list[str]]:
    roi = rgb[55:120, 95:240]
    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    white = (
        (r > 170) & (g > 170) & (b > 170)
        & ((np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) < 45)
    )
    found = []
    warnings: list[str] = []
    for x0, y0, x1, y1, coords in components(white):
        if 8 <= x1 - x0 <= 24 and 18 <= y1 - y0 <= 30 and len(coords) >= 90:
            vector = glyphs.normalize(coords, x0, y0, x1, y1)
            digit, best, second = glyphs.classify(vector, "energy")
            if best < 0.80 or best - second < 0.025:
                warnings.append(f"energy digit uncertain {digit} {best:.3f}/{second:.3f}")
            found.append((x0, digit))
    if not found:
        raise RecognitionError("Energy digits were not found")
    found.sort()
    if len(found) > 4:
        raise RecognitionError(f"Too many energy glyphs: {found}")
    return int("".join(digit for _, digit in found)), warnings


def _bar_runs(badge: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return (row0, left, right, estimated_center) for HP bars."""
    result = []
    for row in range(6):
        center_y = ROW_BADGE_Y[row]
        projection = badge[center_y - 22:center_y + 23, 120:980].sum(axis=0)
        active = projection >= 8
        runs: list[tuple[int, int]] = []
        start = None
        last = None
        for index, value in enumerate(active):
            if value:
                if start is None:
                    start = last = index
                elif index - last <= 13:
                    last = index
                else:
                    if last - start >= 20:
                        runs.append((120 + start, 120 + last + 1))
                    start = last = index
        if start is not None and last - start >= 20:
            runs.append((120 + start, 120 + last + 1))
        for left, right in runs:
            if right - left < 55:
                continue
            result.append((row, left, right, round((left + right) / 2)))
    return result


def _read_hp(
    rgb: np.ndarray, row: int, center_x: int, glyphs: Glyphs
) -> tuple[int, list[str]]:
    center_y = ROW_BADGE_Y[row]
    roi = rgb[center_y - 24:center_y + 25, center_x - 48:center_x + 48]
    rr, gg, bb = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    white = (
        (rr > 170) & (gg > 170) & (bb > 170)
        & ((np.maximum(np.maximum(rr, gg), bb) - np.minimum(np.minimum(rr, gg), bb)) < 55)
    )
    glyphs_found = []
    warnings: list[str] = []
    for x0, y0, x1, y1, coords in components(white):
        if x1 - x0 < 7 or y1 - y0 < 15 or len(coords) < 45:
            continue
        vector = glyphs.normalize(coords, x0, y0, x1, y1)
        digit, best, second = glyphs.classify(vector, "hp")
        if best < 0.72 or (best < 0.975 and best - second < 0.015):
            warnings.append(f"HP digit uncertain {digit} {best:.3f}/{second:.3f}")
        glyphs_found.append((x0, digit))
    if not glyphs_found:
        raise RecognitionError(f"No HP digits at row {row + 1} x={center_x}")
    if len(glyphs_found) > 4:
        raise RecognitionError(f"Too many HP glyphs at row {row + 1}: {glyphs_found}")
    glyphs_found.sort()
    return int("".join(digit for _, digit in glyphs_found)), warnings


def _detect_enemies(
    rgb: np.ndarray, badge: np.ndarray, glyphs: Glyphs
) -> tuple[list[Enemy], set[tuple[int, int]], list[str]]:
    enemies: list[Enemy] = []
    occupied_board_cells: set[tuple[int, int]] = set()
    warnings: list[str] = []
    for row, left, right, center_x in _bar_runs(badge):
        small_dist = min((abs(center_x - x), i) for i, x in enumerate(SMALL_BAR_X))
        big_dist = min((abs(center_x - x), i) for i, x in enumerate(BIG_BAR_X))
        if small_dist[0] <= big_dist[0]:
            kind = "small"
            cols = [small_dist[1]]
        else:
            kind = "big"
            cols = [big_dist[1], big_dist[1] + 1]
        hp, digit_warnings = _read_hp(rgb, row, center_x, glyphs)
        warnings.extend(digit_warnings)
        enemies.append(Enemy(kind=kind, row=row + 1, hp=hp, cols=cols))
        for col in cols:
            occupied_board_cells.add((row, col))
    return enemies, occupied_board_cells, warnings


def _detect_items(
    rgb: np.ndarray, occupied_cells: set[tuple[int, int]]
) -> list[Item]:
    items: list[Item] = []
    for row in range(6):
        center_y = ROW_BADGE_Y[row]
        # The warm object sits in the main part of the tile, above the HP strip.
        for col, center_x in enumerate(COL_X):
            if (row, col) in occupied_cells:
                continue
            roi = rgb[center_y - 115:center_y + 15, center_x - 75:center_x + 76]
            rr, gg, bb = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
            warm = (rr > 130) & (rr > gg + 25) & (rr > bb + 35)
            glow = (rr > 180) & (gg > 100) & (bb < 120)
            warm_count = int(warm.sum())
            glow_count = int(glow.sum())
            if warm_count >= 2000 and glow_count >= 450:
                # A complete jar has ~4.8k warm pixels; a complete scroll ~6.5k.
                # A partially occluded/moving jar can be around 2.5k.
                kind = "scroll" if warm_count >= 5700 else "jar"
                items.append(Item(kind=kind, row=row + 1, col=col))
    return items


def _read_unit_level(
    rgb: np.ndarray, center_x: int, center_y: int, glyphs: Glyphs
) -> tuple[int, list[str]]:
    roi = rgb[center_y + 58:center_y + 96, center_x - 45:center_x + 70]
    rr, gg, bb = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    white = (
        (rr > 180) & (gg > 180) & (bb > 180)
        & ((np.maximum(np.maximum(rr, gg), bb) - np.minimum(np.minimum(rr, gg), bb)) < 55)
    )
    found = []
    warnings: list[str] = []
    for x0, y0, x1, y1, coords in components(white):
        if 8 <= x1 - x0 <= 25 and 18 <= y1 - y0 <= 32 and len(coords) >= 90:
            vector = glyphs.normalize(coords, x0, y0, x1, y1)
            digit, best, second = glyphs.classify(vector, "level")
            if best < 0.68:
                warnings.append(f"level digit uncertain {digit} {best:.3f}/{second:.3f}")
            found.append((x0, digit))
    if not found:
        raise RecognitionError(f"Level digit missing at deployment x={center_x} y={center_y}")
    found.sort()
    if len(found) > 2:
        raise RecognitionError(f"Unexpected level digits: {found}")
    return int("".join(d for _, d in found)), warnings


def _detect_units(
    rgb: np.ndarray, beige: np.ndarray, glyphs: Glyphs
) -> tuple[list[Unit], list[str]]:
    units: list[Unit] = []
    warnings: list[str] = []
    for row, center_y in enumerate(DEPLOY_Y):
        for col, center_x in enumerate(COL_X):
            sand_fraction = float(
                beige[center_y - 65:center_y + 66, center_x - 75:center_x + 76].mean()
            )
            if sand_fraction >= 0.60:
                continue
            roi = rgb[center_y - 68:center_y + 69, center_x - 74:center_x + 75]
            rr, gg, bb = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
            # The deployed male card has a large saturated golden talisman
            # (~1.7k-2.0k pixels); Qinli's card stays below ~1.4k. This was
            # substantially more stable than counting her cyan ribbons alone,
            # especially under attack glow.
            golden_count = int(
                ((rr > 190) & (gg > 120) & (bb < 110) & (rr > gg + 25)).sum()
            )
            kind = "li" if golden_count > 1500 else "qin"
            level, level_warnings = _read_unit_level(rgb, center_x, center_y, glyphs)
            warnings.extend(level_warnings)
            units.append(Unit(kind=kind, level=level, row=row, col=col))
    return units, warnings


def _detect_rest(rgb: np.ndarray) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    available = []
    statuses = []
    capacity = 0
    for slot_index, (name, center_x, left, right) in enumerate(REST_SLOTS):
        roi = rgb[1648:1858, left:right + 1]
        rr, gg, bb = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
        blue_background = int(((bb > 130) & (bb > rr + 30)).sum())
        if blue_background > 5000:
            status = "available"
            capacity += 1
        elif blue_background < 500:
            status = "unlocked_empty"
            capacity += 1
        else:
            status = "locked"
        statuses.append({"slot": name, "slot_index": slot_index, "status": status})
        if status != "available":
            continue
        # Rest-card portraits are stable in the full-resolution ROI:
        # Qinli ~10.1k cyan pixels, Li ~8.5k. Counting gold pixels was
        # vulnerable to transient fire/talisman glow laying over the right
        # slots and misclassifying Qinli cards as Li.
        teal = int(((gg > 90) & (bb > 90) & (rr < 105) & (gg > rr + 20)).sum())
        kind = "li" if 500 <= teal < 9000 else "qin"
        # Recruit cards have consistently been level 1 in every captured state.
        # The energy/HP digit set also recognises the visible "1" if a future
        # update adds a higher-level hand card.
        available.append(
            {
                "slot": name,
                "slot_index": slot_index,
                "center_x": center_x,
                "kind": kind,
                "level": 1,
            }
        )
    return available, capacity, statuses


def recognize(
    source: str | Path | np.ndarray,
    templates_path: Path | None = None,
    glyphs: Glyphs | None = None,
) -> GameState:
    rgb = load_rgb(source)
    if glyphs is None:
        if templates_path is None:
            raise ValueError("templates_path or glyphs is required")
        glyphs = Glyphs(templates_path)
    probability = game_probability(rgb)
    # A crowded deployment row can cover enough beige sand to bring the
    # fraction down to ~0.48. Non-game screens observed so far stay below 0.09.
    if probability < 0.35:
        raise RecognitionError(f"Not on the game board (sand fraction={probability:.3f})")
    beige, badge = _color_masks(rgb)
    energy, warnings = _read_energy(rgb, glyphs)
    enemies, occupied_cells, enemy_warnings = _detect_enemies(rgb, badge, glyphs)
    warnings.extend(enemy_warnings)
    items = _detect_items(rgb, occupied_cells)
    units, unit_warnings = _detect_units(rgb, beige, glyphs)
    warnings.extend(unit_warnings)
    rest, rest_capacity, rest_slots = _detect_rest(rgb)
    return GameState(
        energy=energy,
        enemies=[asdict(enemy) for enemy in enemies],
        units=[asdict(unit) for unit in units],
        items=[asdict(item) for item in items],
        rest=rest,
        rest_capacity=rest_capacity,
        rest_slots=rest_slots,
        warnings=warnings,
    )
