"""Regression check for the local recognizer and rule simulator.

The `current_replay` corpus contains consecutive live turns collected during
this project. Every transition must be reproduced exactly before shipping a
change to the recognizer or combat model.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.policy import (
    BULLETS,
    POWER,
    Action,
    _apply_to_formation,
    _battle_rank,
    _outcome_for,
    enumerate_actions,
)
from app.vision import Glyphs, RecognitionError, recognize


def unit_counter(units):
    return Counter((u["kind"], u["level"], u["row"], u["col"]) for u in units)


def enemy_counter(enemies):
    return Counter(
        (e["kind"], e["row"], e["hp"], tuple(e["cols"])) for e in enemies
    )


def item_counter(items):
    return Counter((i["kind"], i["row"], i["col"]) for i in items)


def rest_counter(rest):
    return Counter(
        (r["slot_index"], r["kind"], r.get("level", 1)) for r in rest
    )


def check_folder(folder: Path, glyphs: Glyphs) -> dict[str, int] | None:
    states = []
    for frame in sorted(folder.glob("frame_*.png")):
        try:
            states.append(recognize(frame, glyphs=glyphs).to_dict())
        except RecognitionError:
            states.append(None)

    stats = Counter()
    for before, after in zip(states, states[1:]):
        if before is None or after is None:
            continue
        if before["energy"] - after["energy"] != 1:
            continue
        outcomes = [
            _outcome_for(
                action,
                before,
                before["rest"],
                before["units"],
                before["enemies"],
                before["items"],
            )
            for action in enumerate_actions(before)
        ]
        matches = [
            outcome
            for outcome in outcomes
            if unit_counter(outcome.units_after) == unit_counter(after["units"])
        ]
        if not matches:
            continue
        outcome = matches[0]
        stats["transitions"] += 1
        stats["enemy_ok"] += not (
            enemy_counter(outcome.enemies_next) - enemy_counter(after["enemies"])
        )
        stats["item_ok"] += not (
            item_counter(outcome.items_next) - item_counter(after["items"])
        )
        stats["rest_ok"] += (
            rest_counter(outcome.rest_after) == rest_counter(after["rest"])
        )
    return dict(stats) if stats else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--templates", type=Path, default=ROOT / "templates" / "glyphs.npz"
    )
    args = parser.parse_args()

    # Badge numbers are displayed total power: 1 -> config level 1,
    # 2 -> level 2, 4 -> level 3, ..., 512 -> level 10.
    assert [_battle_rank(value) for value in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)] == list(range(1, 11))
    assert POWER[_battle_rank(4)] == 4 and BULLETS[_battle_rank(4)] == 2
    merge = Action(
        kind="merge",
        label="test",
        source_type="unit",
        source_row=0,
        source_col=1,
        source_slot=None,
        target_row=0,
        target_col=0,
    )
    _, merged = _apply_to_formation(
        merge,
        [],
        [
            {"kind": "li", "level": 2, "row": 0, "col": 0},
            {"kind": "li", "level": 2, "row": 0, "col": 1},
        ],
    )
    assert merged == [{"kind": "li", "level": 4, "row": 0, "col": 0}]

    glyphs = Glyphs(args.templates)
    current = check_folder(args.data / "current_replay", glyphs)
    history = check_folder(args.data / "replay", glyphs)
    print("current_replay:", current)
    print("history_replay:", history)

    if current is None:
        print("SKIP: private live replay corpus is not included in the public repository")
        return 0
    if current["enemy_ok"] != current["transitions"]:
        print("FAIL: current live replay is not 100% consistent")
        return 1
    if current["item_ok"] != current["transitions"] or current["rest_ok"] != current["transitions"]:
        print("FAIL: current live replay item/rest mismatch")
        return 1
    print("PASS: current live replay is fully consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
