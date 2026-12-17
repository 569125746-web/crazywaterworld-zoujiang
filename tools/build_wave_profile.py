"""Build an empirical multi-run wave profile from one or more fresh-run logs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.offline_bench import WaveCase
from app.wave_profile import build_profile, save_profile


def enemy_key(enemy):
    return enemy["kind"], int(enemy["row"]), int(enemy["hp"]), tuple(enemy["cols"])


def item_key(item):
    return item["kind"], int(item["row"]), int(item["col"])


def load_rows(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def add_transition(waves, round_index, decision, observed):
    expected_enemies = Counter(
        enemy_key(enemy) for enemy in decision["expected"]["enemies_next"]
    )
    observed_enemies = Counter(enemy_key(enemy) for enemy in observed["enemies"])
    new_enemies = [
        value
        for value in (observed_enemies - expected_enemies).elements()
        if value[1] <= 2
    ]
    expected_items = Counter(
        item_key(item) for item in decision["expected"]["items_next"]
    )
    observed_items = Counter(item_key(item) for item in observed["items"])
    new_items = [
        value
        for value in (observed_items - expected_items).elements()
        if value[1] <= 2
    ]
    waves[round_index] = (new_enemies, new_items)


def load_group(paths: list[Path]) -> WaveCase:
    groups = [load_rows(path) for path in paths]
    start = next(row["state"] for row in groups[0] if row["event"] == "start")
    initial = {
        key: start[key]
        for key in ("energy", "rest_capacity", "rest", "units", "enemies", "items")
    }
    initial["enemies"] = [dict(enemy) for enemy in initial["enemies"]]
    for enemy in initial["enemies"]:
        enemy["maxHp"] = int(enemy["hp"])

    waves = {}
    round_base = 0
    pending_decision = None
    for group_index, rows in enumerate(groups):
        if group_index > 0:
            if pending_decision is not None:
                round_base += 1
                observed = next(row["state"] for row in rows if row["event"] == "start")
                add_transition(waves, round_base, pending_decision, observed)
            pending_decision = None
        decision = None
        local_max = 0
        for row in rows:
            if row["event"] == "decision":
                decision = row
                pending_decision = row
            elif row["event"] == "result" and decision is not None:
                local_index = int(row["action_index"])
                local_max = max(local_max, local_index)
                round_index = round_base + local_index
                add_transition(waves, round_index, decision, row["observed"])
                pending_decision = None
        round_base += local_max
    return WaveCase(initial, waves)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="一局日志；断点续跑用逗号连接多个日志",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-round", type=int, default=117)
    args = parser.parse_args()

    cases = [
        load_group([Path(part) for part in value.split(",")])
        for value in args.run
    ]
    profile = build_profile(cases, max_round=args.max_round)
    save_profile(profile, args.output)
    print(
        f"wrote {args.output}: cases={len(cases)} "
        f"rounds={len(profile['rounds'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
