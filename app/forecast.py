"""Rolling-horizon beam search with known upcoming spawn waves."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

from .policy import (
    RECRUIT_VALUE,
    Outcome,
    _copy_enemy,
    _copy_item,
    _copy_unit,
    _danger_after,
    _fixed_horizon,
    _formation_power,
    _item_opportunity_value,
    _outcome_for,
    _rest_capacity,
    enumerate_actions,
    plan,
)


def _step_reward(outcome: Outcome) -> float:
    return (
        40.0
        + outcome.kill_value
        + sum(RECRUIT_VALUE.get(kind, 0.0) for kind in outcome.recruits)
        + outcome.bench_value
    )


def load_wave_schedule(
    path: str | Path,
) -> dict[int, tuple[list[Any], list[Any]]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    waves: dict[int, tuple[list[Any], list[Any]]] = {}
    for round_key, wave in payload["waves"].items():
        enemies = [
            (
                enemy["kind"],
                int(enemy["row"]),
                int(enemy["hp"]),
                tuple(int(col) for col in enemy["cols"]),
            )
            for enemy in wave.get("enemies", [])
        ]
        items = [
            (item["kind"], int(item["row"]), int(item["col"]))
            for item in wave.get("items", [])
        ]
        waves[int(round_key)] = (enemies, items)
    return waves


def _append_wave(
    state: dict[str, Any],
    wave: tuple[list[Any], list[Any]],
) -> dict[str, Any]:
    copied = {
        key: ([dict(v) for v in value] if isinstance(value, list) else value)
        for key, value in state.items()
    }
    for kind, row, hp, cols in wave[0]:
        copied["enemies"].append(
            {
                "kind": kind,
                "row": int(row),
                "hp": int(hp),
                "cols": list(cols),
                "maxHp": int(hp),
            }
        )
    for kind, row, col in wave[1]:
        copied["items"].append(
            {"kind": kind, "row": int(row), "col": int(col)}
        )
    return copied


def _after_outcome(state: dict[str, Any], outcome: Outcome) -> dict[str, Any]:
    return {
        "energy": max(0, int(state.get("energy", 0)) - 1),
        "rest_capacity": _rest_capacity(state),
        "rest": [dict(card) for card in outcome.rest_after],
        "units": [_copy_unit(unit) for unit in outcome.units_after],
        "enemies": [_copy_enemy(enemy) for enemy in outcome.enemies_next],
        "items": [_copy_item(item) for item in outcome.items_next],
    }


def evaluate_state(state: dict[str, Any]) -> float:
    """Static value of a state after upcoming wave has been applied."""
    units = state.get("units", [])
    enemies = state.get("enemies", [])
    items = state.get("items", [])
    rest = state.get("rest", [])
    capacity = _rest_capacity(state)
    # Do not use the static "units never move" horizon here. Beam search has
    # already checked actual mutual losses for each simulated turn, and the
    # leaf value should measure growth and board pressure instead of forcing
    # every turn to align with the currently nearest enemy.
    horizon_value = 120.0 if not enemies else 0.0
    danger = _danger_after(enemies, units)
    power_score, coverage, progression = _formation_power(units)
    future_item_value = _item_opportunity_value(items, units, enemies, rest)
    bench_value = len(rest) * 3.0
    if items and len(rest) >= capacity:
        bench_value -= 90.0 * len(items)
    return (
        horizon_value
        - danger * 24.0
        + coverage * 46.0
        + power_score * 1.65
        + progression * 0.9
        + future_item_value
        + bench_value
    )


def plan_with_forecast(
    state: dict[str, Any],
    waves: dict[int, tuple[list[Any], list[Any]]],
    round_index: int,
    depth: int = 4,
    beam_width: int = 10,
) -> tuple[Outcome, float, list[str]]:
    """Return the first action of the highest-valued forecast beam."""
    base_actions = enumerate_actions(state)
    if not base_actions:
        raise ValueError("No legal partner action is available")

    # Each frontier entry: (estimated_value, cumulative_kills, first_action,
    # first_outcome, state_after_wave, planned_labels)
    frontier: list[tuple[float, float, Any, Outcome, dict[str, Any], list[str]]] = []
    for action in base_actions:
        outcome = _outcome_for(
            action,
            state,
            state.get("rest", []),
            state.get("units", []),
            state.get("enemies", []),
            state.get("items", []),
        )
        if outcome.immediate_loss:
            continue
        state1 = _after_outcome(state, outcome)
        state1 = _append_wave(state1, waves.get(round_index, ([], [])))
        cumulative = _step_reward(outcome)
        value = cumulative + evaluate_state(state1)
        frontier.append(
            (value, cumulative, action, outcome, state1, [action.label])
        )

    if not frontier:
        best, alternatives = plan(state, limit=1)
        return best, best.total_score, [best.action.label]

    frontier.sort(key=lambda row: row[0], reverse=True)
    frontier = frontier[:beam_width]

    for step in range(1, depth):
        candidates = []
        for _value, cumulative, first_action, first_outcome, current, labels in frontier:
            actions = enumerate_actions(current)
            for action in actions:
                outcome = _outcome_for(
                    action,
                    current,
                    current.get("rest", []),
                    current.get("units", []),
                    current.get("enemies", []),
                    current.get("items", []),
                )
                if outcome.immediate_loss:
                    continue
                nxt = _after_outcome(current, outcome)
                nxt = _append_wave(nxt, waves.get(round_index + step, ([], [])))
                nxt_cumulative = cumulative + _step_reward(outcome)
                value = nxt_cumulative + evaluate_state(nxt)
                candidates.append(
                    (
                        value,
                        nxt_cumulative,
                        first_action,
                        first_outcome,
                        nxt,
                        labels + [action.label],
                    )
                )
        if not candidates:
            break
        candidates.sort(key=lambda row: row[0], reverse=True)
        frontier = candidates[:beam_width]

    best_row = max(frontier, key=lambda row: row[0])
    value, _cumulative, first_action, first_outcome, _state, labels = best_row
    # Preserve the true first-turn outcome for live execution/verification,
    # while exposing forecast value as lookahead_score for diagnostics.
    result = replace(
        first_outcome,
        fixed_horizon=max(1, first_outcome.fixed_horizon),
        lookahead_score=value,
        total_score=value,
    )
    return result, value, labels
