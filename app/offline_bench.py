"""Offline wave-schedule benchmark built from a recorded live run."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .policy import Outcome, plan


@dataclass
class WaveCase:
    initial_state: dict[str, Any]
    waves: dict[int, tuple[list[tuple[str, int, int, tuple[int, ...]]], list[tuple[str, int, int]]]]


@dataclass
class BenchResult:
    turns: int
    score: int
    stop_reason: str
    units: int
    bench: int
    action_counts: dict[str, int]
    recruits: int
    placements: int
    lost_items: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "turns": self.turns,
            "score": self.score,
            "stop_reason": self.stop_reason,
            "units": self.units,
            "bench": self.bench,
            "actions": dict(self.action_counts),
            "recruits": self.recruits,
            "placements": self.placements,
            "lost_items": self.lost_items,
        }


def _enemy_key(enemy: dict[str, Any]):
    return (
        enemy["kind"],
        int(enemy["row"]),
        int(enemy["hp"]),
        tuple(enemy["cols"]),
    )


def _item_key(item: dict[str, Any]):
    return item["kind"], int(item["row"]), int(item["col"])


def load_wave_case(log_path: Path) -> WaveCase:
    rows = [
        __import__("json").loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    start = next(row["state"] for row in rows if row["event"] == "start")
    initial = {
        key: start[key]
        for key in ("energy", "rest_capacity", "rest", "units", "enemies", "items")
    }
    initial["enemies"] = [dict(enemy) for enemy in initial["enemies"]]
    for enemy in initial["enemies"]:
        enemy["maxHp"] = int(enemy["hp"])

    waves: dict[int, tuple[list[Any], list[Any]]] = {}
    decision = None
    for row in rows:
        if row["event"] == "decision":
            decision = row
            continue
        if row["event"] != "result" or decision is None:
            continue
        expected_enemies = Counter(
            _enemy_key(enemy) for enemy in decision["expected"]["enemies_next"]
        )
        observed_enemies = Counter(
            _enemy_key(enemy) for enemy in row["observed"]["enemies"]
        )
        # New waves only originate in the top two board rows. Filtering older
        # rows also removes the occasional OCR/model residual from old enemies.
        new_enemies = [
            value
            for value in (observed_enemies - expected_enemies).elements()
            if value[1] <= 2
        ]
        expected_items = Counter(
            _item_key(item) for item in decision["expected"]["items_next"]
        )
        observed_items = Counter(
            _item_key(item) for item in row["observed"]["items"]
        )
        new_items = [
            value
            for value in (observed_items - expected_items).elements()
            if value[1] <= 2
        ]
        waves[int(row["action_index"])] = (new_enemies, new_items)
    return WaveCase(initial, waves)


def run_case(
    case: WaveCase,
    policy: Callable[[dict[str, Any]], Outcome] | None = None,
    max_turns: int | None = None,
) -> BenchResult:
    if policy is None:
        policy = lambda state: plan(state, limit=1)[0]
    state = {
        key: ([dict(v) for v in value] if isinstance(value, list) else value)
        for key, value in case.initial_state.items()
    }
    score = 0
    action_counts: Counter[str] = Counter()
    recruits = placements = lost_items = 0
    last_turn = max_turns or len(case.waves)

    for turn in range(1, last_turn + 1):
        outcome = policy(state)
        doomed = (
            outcome.immediate_loss
            or outcome.fixed_horizon == 0
            or outcome.lookahead_score <= -500_000_000
        )
        if doomed:
            return BenchResult(
                turns=turn - 1,
                score=score,
                stop_reason="doomed",
                units=len(state["units"]),
                bench=len(state["rest"]),
                action_counts=dict(action_counts),
                recruits=recruits,
                placements=placements,
                lost_items=lost_items,
            )

        action_counts[outcome.action.kind] += 1
        recruits += len(outcome.recruits)
        placements += outcome.action.kind == "place"
        disappearing_last_row = sum(
            1
            for item in state["items"]
            if int(item["row"]) == 6 and item not in outcome.items_next
        )
        # A row-6 item disappears either because Li picked it (and it appears
        # in recruits) or because it fell off. Recruits are the best available
        # attribution when several disappear in one turn.
        lost_items += max(0, disappearing_last_row - len(outcome.recruits))
        score += 40 + int(outcome.kill_value)
        state = {
            "energy": state["energy"] - 1,
            "rest_capacity": state["rest_capacity"],
            "rest": [dict(card) for card in outcome.rest_after],
            "units": [dict(unit) for unit in outcome.units_after],
            "enemies": [dict(enemy) for enemy in outcome.enemies_next],
            "items": [dict(item) for item in outcome.items_next],
        }
        wave_enemies, wave_items = case.waves.get(turn, ([], []))
        for kind, row, hp, cols in wave_enemies:
            state["enemies"].append(
                {
                    "kind": kind,
                    "row": row,
                    "hp": hp,
                    "cols": list(cols),
                    "maxHp": hp,
                }
            )
        for kind, row, col in wave_items:
            state["items"].append({"kind": kind, "row": row, "col": col})

    return BenchResult(
        turns=last_turn,
        score=score,
        stop_reason="complete",
        units=len(state["units"]),
        bench=len(state["rest"]),
        action_counts=dict(action_counts),
        recruits=recruits,
        placements=placements,
        lost_items=lost_items,
    )
