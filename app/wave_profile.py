"""Empirical fresh-run wave profile used by online chance-aware planning."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .online_rollout import structured_next_scenarios


def build_profile(
    cases: list[Any],
    max_round: int = 117,
) -> dict[str, Any]:
    rounds: dict[str, dict[str, list[Any]]] = {}
    observed_max = max((len(case.waves) for case in cases), default=0)
    for round_index in range(1, min(max_round, observed_max) + 1):
        small_counts: list[int] = []
        small_hps: list[int] = []
        big_present: list[int] = []
        big_hps: list[int] = []
        item_counts: list[int] = []
        for case in cases:
            wave = case.waves.get(round_index)
            if wave is None:
                continue
            enemies, items = wave
            small = [enemy for enemy in enemies if enemy[0] == "small"]
            big = [enemy for enemy in enemies if enemy[0] == "big"]
            small_counts.append(len(small))
            small_hps.extend(int(enemy[2]) for enemy in small)
            big_present.append(1 if big else 0)
            big_hps.extend(int(enemy[2]) for enemy in big)
            item_counts.append(len(items))
        if small_counts:
            rounds[str(round_index)] = {
                "small_counts": small_counts,
                "small_hps": small_hps,
                "big_present": big_present,
                "big_hps": big_hps,
                "item_counts": item_counts,
            }
    return {
        "observed_cases": len(cases),
        "observed_max_round": observed_max,
        "rounds": rounds,
    }


def save_profile(profile: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_profile(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    target = Path(path)
    if not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def empirical_structured_scenarios(
    action_index: int,
    profile: dict[str, Any] | None,
) -> list[tuple[float, tuple[list[Any], list[Any]]]]:
    if not profile:
        return structured_next_scenarios(action_index)
    row = profile.get("rounds", {}).get(str(action_index))
    if not row or not row.get("small_counts"):
        return structured_next_scenarios(action_index)

    small_counts = [int(value) for value in row["small_counts"]]
    small_hps = [int(value) for value in row.get("small_hps", [])]
    big_present = [int(value) for value in row.get("big_present", [])]
    big_hps = [int(value) for value in row.get("big_hps", [])]
    small_hp = round(sum(small_hps) / len(small_hps)) if small_hps else 1
    big_probability = sum(big_present) / len(big_present) if big_present else 0.0
    big_hp = round(sum(big_hps) / len(big_hps)) if big_hps else max(
        4, int(round(action_index * 0.35))
    )

    counts = Counter(small_counts)
    total_cases = sum(counts.values())
    scenarios: list[tuple[float, tuple[list[Any], list[Any]]]] = []
    regular_total = 1.0 - big_probability
    for count, frequency in counts.items():
        count_probability = regular_total * frequency / total_cases
        if count <= 0:
            scenarios.append((count_probability, ([], [])))
        elif count == 1:
            for column in range(5):
                scenarios.append(
                    (
                        count_probability / 5.0,
                        ([("small", 1, small_hp, (column,))], []),
                    )
                )
        else:
            # Five deterministic cyclic pairs cover the board evenly without
            # expanding to 25 ordered column combinations.
            pairs = [(0, 2), (1, 3), (2, 4), (3, 0), (4, 1)]
            for first, second in pairs:
                scenarios.append(
                    (
                        count_probability / len(pairs),
                        (
                            [
                                ("small", 1, small_hp, (first,)),
                                ("small", 1, small_hp, (second,)),
                            ],
                            [],
                        ),
                    )
                )
    if big_probability > 0:
        # Big waves in the observed runs usually also include a regular small
        # spawn. Cover every small column for each adjacent pair.
        for left in range(4):
            for small_col in range(5):
                scenarios.append(
                    (
                        big_probability / 20.0,
                        (
                            [
                                ("big", 1, big_hp, (left, left + 1)),
                                ("small", 1, small_hp, (small_col,)),
                            ],
                            [],
                        ),
                    )
                )
    return scenarios or structured_next_scenarios(action_index)
