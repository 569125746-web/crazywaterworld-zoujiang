"""Chance-aware one-step rollout for random fresh-run waves."""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Any

from .forecast import _after_outcome, _append_wave, evaluate_state
from .policy import Outcome, plan


def sample_wave(
    action_index: int,
    rng: random.Random,
) -> tuple[list[tuple[str, int, int, tuple[int, ...]]], list[tuple[str, int, int]]]:
    """Sample one plausible post-action wave from two observed fresh runs.

    The sampler intentionally predicts only structure and rough HP scaling.
    Columns and item types stay random because real runs were observed to
    randomize them.
    """
    enemies: list[tuple[str, int, int, tuple[int, ...]]] = []
    items: list[tuple[str, int, int]] = []

    # Regular wave: usually one small enemy, sometimes none or a second one.
    roll = rng.random()
    small_count = 0 if roll < 0.14 else (2 if roll > 0.87 else 1)
    base_hp = 1 + max(0, (action_index - 6) // 4)
    for spawn_index in range(small_count):
        row = 1 if spawn_index == 0 or rng.random() < 0.55 else 2
        hp = max(1, base_hp + rng.randint(-1, 3))
        enemies.append(("small", row, hp, (rng.randrange(5),)))

    # Big waves happen around 9, 19, 29/30, 39... with slight drift.
    phase = (action_index - 9) % 10
    big_probability = 0.78 if phase == 0 else (0.22 if phase == 1 else 0.0)
    if action_index >= 8 and rng.random() < big_probability:
        left = rng.randrange(4)
        big_hp = max(4, int(round(action_index * 0.35)) + rng.randint(-2, 2))
        enemies.append(("big", 1, big_hp, (left, left + 1)))

    # Items appear intermittently; occasional double-drop is possible.
    if rng.random() < 0.18:
        items.append(
            (
                rng.choice(("jar", "scroll")),
                1,
                rng.randrange(5),
            )
        )
        if rng.random() < 0.10:
            items.append(
                (
                    rng.choice(("jar", "scroll")),
                    rng.choice((1, 2)),
                    rng.randrange(5),
                )
            )
    return enemies, items


def structured_next_scenarios(
    action_index: int,
) -> list[tuple[float, tuple[list[Any], list[Any]]]]:
    """Deterministic coverage scenarios for the upcoming wave."""
    phase = (action_index - 9) % 10
    big_probability = 0.78 if phase == 0 else (0.22 if phase == 1 else 0.0)
    small_weight = (1.0 - big_probability) / 5.0
    small_hp = 2 + max(0, (action_index - 6) // 4)
    scenarios: list[tuple[float, tuple[list[Any], list[Any]]]] = []
    for column in range(5):
        scenarios.append(
            (
                small_weight,
                ([("small", 1, small_hp, (column,))], []),
            )
        )
    if big_probability > 0:
        big_hp = max(4, int(round(action_index * 0.35)))
        for left in range(4):
            scenarios.append(
                (
                    big_probability / 4.0,
                    ([("big", 1, big_hp, (left, left + 1))], []),
                )
            )
    return scenarios


def plan_with_online_rollout(
    state: dict[str, Any],
    action_index: int,
    samples: int = 12,
    seed: int | None = None,
    chance_weight: float = 0.05,
    candidate_limit: int = 16,
    profile: dict[str, Any] | None = None,
) -> tuple[Outcome, float]:
    """Use random next-wave expectation as a small correction to the base plan."""
    _, candidates = plan(state, limit=candidate_limit)
    safe = [outcome for outcome in candidates if not outcome.immediate_loss]
    if not safe:
        best, _ = plan(state, limit=1)
        return best, best.total_score

    # Deterministic column-coverage scenarios are far less noisy than a small
    # Monte Carlo batch and directly answer: can this formation absorb a wave
    # arriving in any column?
    if profile is not None:
        from .wave_profile import empirical_structured_scenarios

        scenarios = empirical_structured_scenarios(action_index, profile)
    else:
        scenarios = structured_next_scenarios(action_index)
    scored: list[tuple[float, float, Outcome]] = []
    for outcome in safe:
        after = _after_outcome(state, outcome)
        future_values = []
        weighted_values = []
        for probability, wave in scenarios:
            next_state = _append_wave(after, wave)
            weighted_values.append(probability * evaluate_state(next_state))
        expected_future = sum(weighted_values) / sum(
            probability for probability, _wave in scenarios
        )
        effective = outcome.total_score + chance_weight * expected_future
        scored.append((effective, expected_future, outcome))
    scored.sort(key=lambda row: row[0], reverse=True)
    effective, expected_future, best_outcome = scored[0]
    result = replace(
        best_outcome,
        lookahead_score=expected_future,
        total_score=effective,
    )
    return result, expected_future
