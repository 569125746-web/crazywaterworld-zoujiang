"""Extract observed waves from a live log and extend them to the 117-bottle run.

Waves 1..observed are exact records. Later rounds are explicitly marked as an
extrapolation of the last observed 10-round block with increasing HP.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path


def key_enemy(enemy):
    return enemy["kind"], int(enemy["row"]), int(enemy["hp"]), tuple(enemy["cols"])


def key_item(item):
    return item["kind"], int(item["row"]), int(item["col"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=117)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    decision = None
    waves: dict[int, dict[str, list]] = {}
    for row in rows:
        if row["event"] == "decision":
            decision = row
            continue
        if row["event"] != "result" or decision is None:
            continue
        expected_enemies = Counter(
            key_enemy(enemy) for enemy in decision["expected"]["enemies_next"]
        )
        observed_enemies = Counter(
            key_enemy(enemy) for enemy in row["observed"]["enemies"]
        )
        new_enemies = [
            value
            for value in (observed_enemies - expected_enemies).elements()
            if value[1] <= 2
        ]
        expected_items = Counter(
            key_item(item) for item in decision["expected"]["items_next"]
        )
        observed_items = Counter(
            key_item(item) for item in row["observed"]["items"]
        )
        new_items = [
            value
            for value in (observed_items - expected_items).elements()
            if value[1] <= 2
        ]
        waves[int(row["action_index"])] = {
            "enemies": [
                {"kind": kind, "row": row_no, "hp": hp, "cols": list(cols)}
                for kind, row_no, hp, cols in new_enemies
            ],
            "items": [
                {"kind": kind, "row": row_no, "col": col}
                for kind, row_no, col in new_items
            ],
        }

    observed = len(waves)
    extended = copy.deepcopy(waves)
    if observed >= 10:
        for round_index in range(observed + 1, args.rounds + 1):
            source_round = 65 + ((round_index - 65) % 10)
            if source_round not in waves:
                source_round = observed - 9 + ((round_index - observed - 1) % 10)
            block = (round_index - observed - 1) // 10
            add_small = 3 * (block + 1)
            add_big = 6 * (block + 1)
            source = waves[source_round]
            extended[round_index] = {
                "enemies": [
                    {
                        **enemy,
                        "hp": int(enemy["hp"])
                        + (add_big if enemy["kind"] == "big" else add_small),
                    }
                    for enemy in source["enemies"]
                ],
                "items": copy.deepcopy(source["items"]),
            }

    payload = {
        "source_log": str(args.log),
        "observed_rounds": observed,
        "extrapolated_rounds": list(range(observed + 1, args.rounds + 1)),
        "waves": {str(key): value for key, value in sorted(extended.items())},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {args.output}: observed={observed}, total={args.rounds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
