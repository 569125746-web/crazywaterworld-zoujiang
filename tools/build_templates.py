"""Build local digit templates from the captured 1080x1920 replay corpus.

No network or OCR service is involved. The replay frames are only used during
development; the runtime loads the small generated NPZ file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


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
                    if 0 <= ny < height and 0 <= nx < width and not seen[ny, nx] and mask[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        result.append((min(xs), min(ys), max(xs) + 1, max(ys) + 1, coords))
    return result


def normalized(coords: list[tuple[int, int]], x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    patch = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    for yy, xx in coords:
        patch[yy - y0, xx - x0] = 1.0
    image = Image.fromarray((patch * 255).astype("uint8")).resize(
        (28, 36), Image.Resampling.LANCZOS
    )
    return np.asarray(image, dtype=np.float32).reshape(-1) / 255.0


def cluster(samples: list[dict], threshold: float) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for sample in samples:
        best = None
        best_score = 0.0
        vector = sample["vector"]
        norm = np.linalg.norm(vector) + 1e-9
        for index, group in enumerate(groups):
            centroid = np.mean([item["vector"] for item in group], axis=0)
            score = float(vector @ centroid / (norm * (np.linalg.norm(centroid) + 1e-9)))
            if score > best_score:
                best_score = score
                best = index
        if best is not None and best_score > threshold:
            groups[best].append(sample)
        else:
            groups.append([sample])
    return groups


def is_game_frame(rgb: np.ndarray) -> bool:
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    beige = (r > 150) & (g > 120) & (b > 70) & (r > g + 10) & (g > b + 20)
    return float(beige[1150:1470, 130:970].mean()) >= 0.50


def hp_glyphs(rgb: np.ndarray) -> list[dict]:
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    badge = (
        (r >= 100) & (r <= 175)
        & (g >= 145) & (g <= 220)
        & (b >= 140) & (b <= 225)
        & (g - r >= 22) & (b - r >= 18)
    )
    samples = []
    for row in range(6):
        center_y = 253 + 164 * row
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
            center_x = round((left + right) / 2)
            roi = rgb[center_y - 24:center_y + 25, center_x - 48:center_x + 48]
            rr, gg, bb = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
            white = (
                (rr > 170) & (gg > 170) & (bb > 170)
                & ((np.maximum(np.maximum(rr, gg), bb) - np.minimum(np.minimum(rr, gg), bb)) < 55)
            )
            for x0, y0, x1, y1, coords in components(white):
                if x1 - x0 < 7 or y1 - y0 < 15 or len(coords) < 45:
                    continue
                samples.append({"vector": normalized(coords, x0, y0, x1, y1)})
    return samples


def energy_glyphs(rgb: np.ndarray) -> list[dict]:
    roi = rgb[55:120, 95:240]
    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    white = (
        (r > 170) & (g > 170) & (b > 170)
        & ((np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) < 45)
    )
    samples = []
    for x0, y0, x1, y1, coords in components(white):
        if 8 <= x1 - x0 <= 24 and 18 <= y1 - y0 <= 30 and len(coords) >= 90:
            samples.append({"vector": normalized(coords, x0, y0, x1, y1)})
    return samples


def level_glyphs(rgb: np.ndarray) -> list[dict]:
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    beige = (r > 150) & (g > 120) & (b > 70) & (r > g + 10) & (g > b + 20)
    samples = []
    for center_y in (1220, 1380):
        for center_x in (211, 380, 548, 718, 889):
            if float(beige[center_y - 65:center_y + 66, center_x - 75:center_x + 76].mean()) >= 0.60:
                continue
            roi = rgb[center_y + 58:center_y + 96, center_x - 45:center_x + 70]
            rr, gg, bb = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
            white = (
                (rr > 180) & (gg > 180) & (bb > 180)
                & ((np.maximum(np.maximum(rr, gg), bb) - np.minimum(np.minimum(rr, gg), bb)) < 55)
            )
            candidates = [
                item for item in components(white)
                if 8 <= item[2] - item[0] <= 25
                and 18 <= item[3] - item[1] <= 32
                and len(item[4]) >= 90
            ]
            if len(candidates) != 1:
                continue
            x0, y0, x1, y1, coords = candidates[0]
            samples.append({"vector": normalized(coords, x0, y0, x1, y1)})
    return samples


def centroid(group: list[dict]) -> np.ndarray:
    value = np.mean([item["vector"] for item in group], axis=0)
    return (value / (np.linalg.norm(value) + 1e-9)).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("replay_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    hp_samples: list[dict] = []
    energy_samples: list[dict] = []
    level_samples: list[dict] = []
    for directory in args.replay_dirs:
        for path in sorted(directory.glob("*.png")):
            rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
            if not is_game_frame(rgb):
                continue
            hp_samples.extend(hp_glyphs(rgb))
            energy_samples.extend(energy_glyphs(rgb))
            level_samples.extend(level_glyphs(rgb))

    hp_groups = cluster(hp_samples, 0.89)
    energy_groups = cluster(energy_samples, 0.88)
    level_groups = cluster(level_samples, 0.86)

    # Cluster order is deterministic for the sorted captured corpus.
    hp_labels = ["1", "2", "4", "3", "7", "5", "6", "8", "9"]
    energy_labels = ["5", "1", "0", "4", "9", "8", "7", "6", "3", "2"]
    level_labels = ["1", "2", "4"]
    if len(hp_groups) != len(hp_labels) or len(energy_groups) != len(energy_labels):
        raise SystemExit(
            f"Unexpected cluster count: hp={len(hp_groups)} energy={len(energy_groups)}"
        )

    arrays = {}
    for label, group in zip(hp_labels, hp_groups):
        if label != "junk":
            arrays[f"hp_{label}"] = centroid(group)
    for label, group in zip(energy_labels, energy_groups):
        arrays[f"energy_{label}"] = centroid(group)
    for label, group in zip(level_labels, level_groups):
        arrays[f"level_{label}"] = centroid(group)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(
        {
            "hp_samples": len(hp_samples),
            "energy_samples": len(energy_samples),
            "level_samples": len(level_samples),
            "arrays": sorted(arrays),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
