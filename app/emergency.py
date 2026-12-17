"""Strict emergency evaluator for fire/freeze talismans.

Items are proposed only when every ordinary partner action would lose the
run immediately. The evaluator then tests the complete resulting state and
requires the item to restore a meaningful survivable horizon.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .policy import (
    Outcome,
    _copy_enemy,
    _outcome_for,
    _state_after_outcome,
    enumerate_actions,
    plan,
)


@dataclass
class EmergencyDecision:
    kind: str  # fire | freeze
    column: int | None
    reason: str
    post_horizon: int
    removed_hp: int
    followup_action: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _state_without_column(state: dict[str, Any], column: int) -> tuple[dict[str, Any], int]:
    survivors = []
    removed_hp = 0
    for enemy in state.get("enemies", []):
        if column in enemy["cols"]:
            removed_hp += int(enemy["hp"])
        else:
            survivors.append(_copy_enemy(enemy))
    copy = {
        "energy": int(state.get("energy", 0)),
        "rest_capacity": int(state.get("rest_capacity", 2)),
        "rest": [dict(card) for card in state.get("rest", [])],
        "units": [dict(unit) for unit in state.get("units", [])],
        "enemies": survivors,
        "items": [dict(item) for item in state.get("items", [])],
    }
    return copy, removed_hp


def evaluate_emergency(
    state: dict[str, Any],
    fire_available: int,
    freeze_available: int,
    min_fire_horizon: int = 6,
    min_freeze_horizon: int = 3,
) -> EmergencyDecision | None:
    """Return the best necessary item use, or None if none is justified."""
    ordinary_best, _ = plan(state, limit=1)
    doomed = (
        ordinary_best.immediate_loss
        or ordinary_best.fixed_horizon == 0
        or ordinary_best.lookahead_score <= -500_000_000
    )
    if not doomed:
        return None

    candidates: list[EmergencyDecision] = []

    if fire_available > 0:
        for column in range(5):
            post_state, removed_hp = _state_without_column(state, column)
            if removed_hp <= 0:
                continue
            try:
                followup, _ = plan(post_state, limit=1)
            except (ValueError, StopIteration):
                continue
            if followup.immediate_loss or followup.fixed_horizon < min_fire_horizon:
                continue
            candidates.append(
                EmergencyDecision(
                    kind="fire",
                    column=column,
                    reason=(
                        f"fire clears column {column + 1}: {removed_hp} HP removed, "
                        f"survival horizon restored to {followup.fixed_horizon}"
                    ),
                    post_horizon=followup.fixed_horizon,
                    removed_hp=removed_hp,
                    followup_action=followup.action.label,
                )
            )

    if freeze_available > 0:
        frozen_state = dict(state)
        frozen_state["frozen"] = True
        rest = [dict(card) for card in state.get("rest", [])]
        units = [dict(unit) for unit in state.get("units", [])]
        enemies = [_copy_enemy(enemy) for enemy in state.get("enemies", [])]
        items = [dict(item) for item in state.get("items", [])]
        frozen_outcomes: list[Outcome] = []
        for action in enumerate_actions(frozen_state):
            outcome = _outcome_for(
                action, frozen_state, rest, units, enemies, items
            )
            # Ignore the ordinary-loss sentinel: freeze prevents that advance.
            outcome.immediate_loss = False
            frozen_outcomes.append(outcome)
        frozen_outcomes.sort(key=lambda outcome: outcome.total_score, reverse=True)
        for outcome in frozen_outcomes[:24]:
            post_state = _state_after_outcome(frozen_state, outcome)
            post_state.pop("frozen", None)
            try:
                followup, _ = plan(post_state, limit=1)
            except (ValueError, StopIteration):
                continue
            if followup.immediate_loss or followup.fixed_horizon < min_freeze_horizon:
                continue
            candidates.append(
                EmergencyDecision(
                    kind="freeze",
                    column=None,
                    reason=(
                        "freeze is required now; with one extra turn the best "
                        f"follow-up is {outcome.action.label}, restoring survival "
                        f"horizon to {followup.fixed_horizon}"
                    ),
                    post_horizon=followup.fixed_horizon,
                    removed_hp=0,
                    followup_action=f"{outcome.action.label} -> {followup.action.label}",
                )
            )
            break

    if not candidates:
        return None
    # Prefer the item that restores the longest survivable horizon; at equal
    # horizon prefer the one removing more immediate threat.
    candidates.sort(
        key=lambda item: (item.post_horizon, item.removed_hp),
        reverse=True,
    )
    return candidates[0]
