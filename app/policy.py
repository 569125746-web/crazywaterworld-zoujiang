"""Fast rule-based planner for 走江踏浪.

The planner enumerates every legal placement/move/merge/swap, simulates one
complete player action plus the enemy advance, rejects actions that would let
an enemy enter the formation, then scores the survivors by urgency, coverage
and long-term carry development.

Consumable talismans are deliberately absent from the action space. A later
emergency-only layer may propose one, but ordinary turns can never spend them.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


DRAG_X = (215, 380, 548, 718, 889)
DRAG_Y = (1220, 1380)
REST_DRAG_Y = 1750
REST_DRAG_X = (318, 536, 736)


POWER = {level: 1 << (level - 1) for level in range(1, 11)}
BULLETS = {1: 1, 2: 2, 3: 2}
for _level in range(4, 11):
    BULLETS[_level] = 4
MAX_DISPLAY_POWER = 512
RECRUIT_VALUE = {"qin": 650.0, "li": 650.0}
PLACE_BONUS = 40.0
PLACE_FULL_REST_BONUS = 30.0
PLACE_NEAR_FULL_REST_BONUS = 70.0
MERGE_BONUS = 24.0
ITEM_LOSS_PENALTY = 450.0
BENCH_BLOCK_PENALTY = 90.0
DEFER_PLACE_PENALTY = 45.0
BENCH_UNLOCK_MERGE_BONUS = 0.0
LOOKAHEAD_WEIGHT = 0.12
ENABLE_LOOKAHEAD = True
HORIZON_CAP = 3
HORIZON_RATE = 80.0
HORIZON_TAIL_RATE = 40.0
SAFE_HORIZON = 6
MID_HORIZON = 4
MID_SAFE_FACTOR = 1.0
EARLY_MERGE_PENALTY_SAFE = 0.0
EARLY_MERGE_PENALTY_MID = 0.0


def _battle_rank(displayed_power: int) -> int:
    """Map the badge's displayed total power (1,2,4,...512) to config level."""
    value = max(1, min(MAX_DISPLAY_POWER, int(displayed_power)))
    return value.bit_length()


@dataclass
class Action:
    kind: str  # place | move | merge | swap
    label: str
    source_type: str  # rest | unit
    source_row: int | None
    source_col: int | None
    source_slot: int | None
    target_row: int
    target_col: int
    unit_kind: str | None = None
    from_xy: tuple[int, int] = (0, 0)
    to_xy: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Outcome:
    action: Action
    rest_after: list[dict[str, Any]]
    units_after: list[dict[str, Any]]
    enemies_after_attack: list[dict[str, Any]]
    enemies_next: list[dict[str, Any]]
    items_next: list[dict[str, Any]]
    killed: list[dict[str, Any]]
    damage: int
    recruits: list[str]
    immediate_loss: bool
    fixed_horizon: int
    danger: float
    heal_value: float
    kill_value: float
    coverage: int
    formation_power: float
    progression: float
    item_value: float = 0.0
    bench_value: float = 0.0
    base_score: float = 0.0
    lookahead_score: float = 0.0
    total_score: float = 0.0


def _copy_enemy(enemy: dict[str, Any]) -> dict[str, Any]:
    copied = {
        "kind": enemy["kind"],
        "row": int(enemy["row"]),
        "hp": int(enemy["hp"]),
        "cols": list(enemy["cols"]),
    }
    if "maxHp" in enemy:
        copied["maxHp"] = int(enemy["maxHp"])
    return copied


def _copy_unit(unit: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": unit["kind"],
        "level": int(unit["level"]),
        "row": int(unit["row"]),
        "col": int(unit["col"]),
    }


def _copy_item(item: dict[str, Any]) -> dict[str, Any]:
    return {"kind": item["kind"], "row": int(item["row"]), "col": int(item["col"])}


def _rest_capacity(state: dict[str, Any]) -> int:
    return int(state.get("rest_capacity") or max(1, len(state.get("rest", []))))


def _apply_to_formation(
    action: Action,
    rest: list[dict[str, Any]],
    units: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rest_after = [dict(item) for item in rest]
    units_after = [_copy_unit(unit) for unit in units]

    if action.kind == "place":
        slot = int(action.source_slot or 0)
        card_index = next(
            (
                index
                for index, card in enumerate(rest_after)
                if int(card.get("slot_index", index)) == slot
            ),
            None,
        )
        if card_index is None:
            raise ValueError(f"Rest card is no longer present in slot {slot}")
        card = rest_after.pop(card_index)
        units_after.append(
            {
                "kind": card["kind"],
                "level": int(card.get("level", 1)),
                "row": action.target_row,
                "col": action.target_col,
            }
        )
        return rest_after, units_after

    source = next(
        i
        for i, unit in enumerate(units_after)
        if unit["row"] == action.source_row and unit["col"] == action.source_col
    )
    if action.kind == "move":
        units_after[source]["row"] = action.target_row
        units_after[source]["col"] = action.target_col
    elif action.kind == "merge":
        target = next(
            i
            for i, unit in enumerate(units_after)
            if unit["row"] == action.target_row and unit["col"] == action.target_col
        )
        # The number on a deployed card is total attack power, not the config
        # row. Merging two equal cards doubles it: 1+1 -> 2, 2+2 -> 4,
        # 4+4 -> 8, ... until the configured 512 maximum.
        units_after[target]["level"] = min(
            MAX_DISPLAY_POWER, int(units_after[target]["level"]) * 2
        )
        units_after.pop(source)
    elif action.kind == "swap":
        target = next(
            i
            for i, unit in enumerate(units_after)
            if unit["row"] == action.target_row and unit["col"] == action.target_col
        )
        units_after[source]["row"], units_after[target]["row"] = (
            units_after[target]["row"],
            units_after[source]["row"],
        )
        units_after[source]["col"], units_after[target]["col"] = (
            units_after[target]["col"],
            units_after[source]["col"],
        )
    else:
        raise ValueError(f"Unknown action kind: {action.kind}")
    return rest_after, units_after


def _add_recruits(
    rest: list[dict[str, Any]], recruits: list[str], capacity: int
) -> None:
    """Put newly recruited cards into the first actually free rest slots."""
    occupied = {
        int(card.get("slot_index", index)) for index, card in enumerate(rest)
    }
    for kind in recruits:
        if len(rest) >= capacity:
            break
        free_slot = next(
            (slot for slot in range(capacity) if slot not in occupied), None
        )
        if free_slot is None:
            break
        rest.append({"kind": kind, "level": 1, "slot_index": free_slot})
        occupied.add(free_slot)


def _attack_round(
    units: list[dict[str, Any]],
    enemies: list[dict[str, Any]],
    items: list[dict[str, Any]],
    rest_count: int,
    rest_capacity: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int, list[str]]:
    """Apply one player attack.

    Li's charms consume a finite number of shots. A charm picks up a special
    item whenever one is present in its column; otherwise it hits the nearest
    enemy (largest row number). Qinli's lightning damages every enemy in her
    column. A big enemy occupies two adjacent columns.

    Units are resolved from the bottom deployment row upwards, left to right.
    The ordering matters when one unit kills a target and a later Li volley
    retargets.
    """

    enemies_left = [_copy_enemy(enemy) for enemy in enemies]
    items_left = [_copy_item(item) for item in items]
    killed: list[dict[str, Any]] = []
    recruits: list[str] = []
    damage = 0

    # Continuous live replays resolve the bottom deployment row first, then the
    # top row; within a row columns are resolved left to right.
    ordered_units = sorted(
        units, key=lambda unit: (-int(unit["row"]), int(unit["col"]))
    )
    for unit in ordered_units:
        displayed_power = int(unit["level"])
        level = _battle_rank(displayed_power)
        power = POWER[level]
        unit_col = int(unit["col"])

        if unit["kind"] == "li":
            # `power` is the total damage of a volley; `bulletCount` is the
            # number of equal chunks it is split into. For example, Li L2 is
            # 2 charms x 1 damage = 2 total, not 2 charms x 2 damage.
            shot_count = BULLETS[level]
            shot_power = max(1, power // shot_count)
            for _ in range(shot_count):
                # Enemies and special items compete as physical blockers. A
                # charm hits whichever is nearest to the formation (largest
                # row); an item only consumes it when the item is not farther
                # away than the nearest enemy.
                target_item_index = None
                target_item_row = -1
                for index, item in enumerate(items_left):
                    if item["col"] == unit_col and item["row"] > target_item_row:
                        target_item_row = item["row"]
                        target_item_index = index
                target_enemy_index = None
                target_enemy_row = -1
                for index, enemy in enumerate(enemies_left):
                    if unit_col in enemy["cols"] and enemy["row"] > target_enemy_row:
                        target_enemy_row = enemy["row"]
                        target_enemy_index = index

                if (
                    target_item_index is not None
                    and (
                        target_enemy_index is None
                        or target_item_row >= target_enemy_row
                    )
                ):
                    item = items_left.pop(target_item_index)
                    if rest_count < rest_capacity:
                        recruits.append("qin" if item["kind"] == "jar" else "li")
                        rest_count += 1
                    continue
                if target_enemy_index is None:
                    continue
                enemy = enemies_left[target_enemy_index]
                applied = min(shot_power, enemy["hp"])
                enemy["hp"] -= applied
                damage += applied
                if enemy["hp"] <= 0:
                    killed.append(enemies_left.pop(target_enemy_index))
        else:
            # Qinli damages every enemy crossing her own column. A big enemy
            # lists both occupied columns, so it is hit once by this unit.
            survivors = []
            for enemy in enemies_left:
                if unit_col in enemy["cols"]:
                    applied = min(power, enemy["hp"])
                    enemy["hp"] -= applied
                    damage += applied
                    if enemy["hp"] <= 0:
                        killed.append(enemy)
                    else:
                        survivors.append(enemy)
                else:
                    survivors.append(enemy)
            enemies_left = survivors

    return enemies_left, items_left, killed, recruits, damage, []


def _advance(
    enemies: list[dict[str, Any]], items: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], bool, list[dict[str, Any]]]:
    survivors = []
    loss = False
    for enemy in enemies:
        moved = _copy_enemy(enemy)
        moved["row"] += 1
        if moved["row"] > 6:
            loss = True
        else:
            survivors.append(moved)
    moved_items = []
    for item in items:
        moved = _copy_item(item)
        moved["row"] += 1
        if moved["row"] <= 6:
            moved_items.append(moved)
    return survivors, loss, moved_items


def _formation_power(units: list[dict[str, Any]]) -> tuple[float, int, float]:
    li_by_col = [0.0] * 5
    qin_by_col = [0.0] * 5
    progression = 0.0
    for unit in units:
        level = _battle_rank(int(unit["level"]))
        power = POWER[level]
        if unit["kind"] == "li":
            value = float(power)
            li_by_col[unit["col"]] += value
        else:
            value = float(power)
            qin_by_col[unit["col"]] += value
        # Concavity rewards keeping upgraded units instead of many scattered
        # level-1 cards, while Li's multiplicative volley already contributes
        # strongly through `value`.
        progression += level * level * (1.35 if unit["kind"] == "li" else 1.0)
    coverage = sum(1 for col in range(5) if li_by_col[col] + qin_by_col[col] > 0)
    # Balance matters because future waves spawn in every column. This is a
    # capped per-column value so one giant carry cannot fully hide an empty lane.
    lane_values = []
    for col in range(5):
        strength = li_by_col[col] + qin_by_col[col]
        lane_values.append(min(48.0, strength) ** 0.72)
    power_score = sum(li_by_col) + 0.95 * sum(qin_by_col) + 9.0 * sum(lane_values)
    return power_score, coverage, progression


def _item_opportunity_value(
    items: list[dict[str, Any]],
    units: list[dict[str, Any]],
    enemies: list[dict[str, Any]],
    rest: list[dict[str, Any]],
) -> float:
    """Value future recruits that can still be collected before falling off.

    A deployed or benched Li can reach any chosen column in one future turn,
    so every item with at least one remaining turn is actionable. Items in a
    column that already has Li are substantially more likely to be collected.
    """
    if not items:
        return 0.0
    deployed_li_cols = {
        int(unit["col"]) for unit in units if unit["kind"] == "li"
    }
    has_li = bool(deployed_li_cols) or any(
        card["kind"] == "li" for card in rest
    )
    if not has_li:
        return 0.0

    total = 0.0
    for item in items:
        col = int(item["col"])
        row = int(item["row"])
        turns_left = max(1, 7 - row)
        urgency = 1.0 if turns_left <= 2 else 0.85
        base = RECRUIT_VALUE["qin" if item["kind"] == "jar" else "li"]
        if col in deployed_li_cols:
            blocker = any(
                col in enemy["cols"] and int(enemy["row"]) > row
                for enemy in enemies
            )
            factor = 0.72 if blocker else 1.0
        else:
            # One action can move or deploy Li into the item's column.
            factor = 0.82
        total += base * factor * urgency
    return total


def _danger_after(enemies: list[dict[str, Any]], units: list[dict[str, Any]]) -> float:
    """Damage-independent urgency: nearest rows dominate."""
    danger = 0.0
    for enemy in enemies:
        row = enemy["row"]
        turns = max(1, 7 - row)
        # Once at row 4+, a surviving enemy is a concrete emergency.
        urgency = max(0.0, 4.5 - turns)
        danger += urgency * urgency * (2.4 if enemy["kind"] == "big" else 1.0)
        danger += (enemy["hp"] / max(1, turns)) * (0.55 if turns > 1 else 2.2)
    return danger


def _fixed_horizon(
    units: list[dict[str, Any]],
    enemies: list[dict[str, Any]],
    items: list[dict[str, Any]],
    rest_count: int,
    rest_capacity: int,
    limit: int = 14,
) -> int:
    """How many future rounds the current formation survives without help."""
    current = [_copy_enemy(enemy) for enemy in enemies]
    item_list = [_copy_item(item) for item in items]
    if not current:
        return limit
    for future in range(limit):
        left, item_list, _killed, _recruits, _damage, _ = _attack_round(
            units, current, item_list, rest_count, rest_capacity
        )
        current, loss, item_list = _advance(left, item_list)
        if loss:
            return future
        if not current:
            return limit
    return limit


def _outcome_for(
    action: Action,
    state: dict[str, Any],
    rest: list[dict[str, Any]],
    units: list[dict[str, Any]],
    enemies: list[dict[str, Any]],
    items: list[dict[str, Any]],
) -> Outcome:
    rest_after, units_after = _apply_to_formation(action, rest, units)
    left, items_left, killed, recruits, damage, _ = _attack_round(
        units_after,
        enemies,
        items,
        len(rest_after),
        _rest_capacity(state),
    )
    _add_recruits(rest_after, recruits, _rest_capacity(state))
    if state.get("frozen"):
        # Freeze lasts for the upcoming enemy phase only. Items keep moving,
        # while enemies stay on their current row for this turn.
        next_enemies = [_copy_enemy(enemy) for enemy in left]
        loss = False
        _, _, next_items = _advance([], items_left)
    else:
        next_enemies, loss, next_items = _advance(left, items_left)
    horizon = 0 if loss else _fixed_horizon(
        units_after,
        next_enemies,
        next_items,
        len(rest_after),
        _rest_capacity(state),
    )
    danger = _danger_after(left, units_after)
    # `heal` means reducing pressure: kill value, raw damage, and pushing the
    # fixed survival horizon outward.
    kill_value = sum(
        int(enemy.get("maxHp", enemy["hp"])) for enemy in killed
    )
    heal_value = damage + 4.0 * kill_value
    power_score, coverage, progression = _formation_power(units_after)
    capacity = _rest_capacity(state)
    picked_item_count = max(0, len(items) - len(items_left))
    wasted_pickups = max(0, picked_item_count - len(recruits))
    expired_items = sum(1 for item in items_left if int(item["row"]) >= 6)
    immediate_recruit_value = sum(RECRUIT_VALUE.get(kind, 0.0) for kind in recruits)
    future_item_value = _item_opportunity_value(
        next_items, units_after, next_enemies, rest_after
    )
    item_value = (
        immediate_recruit_value
        + future_item_value
        - wasted_pickups * RECRUIT_VALUE["li"]
        - expired_items * ITEM_LOSS_PENALTY
    )

    # Bench-development incentives apply only when the board is not in an
    # immediate survival emergency. Under pressure, defense and cleanup win.
    safe_factor = (
        1.0
        if horizon >= SAFE_HORIZON
        else (MID_SAFE_FACTOR if horizon >= MID_HORIZON else 0.0)
    )
    bench_value = len(rest_after) * 3.0
    if action.kind == "place":
        bench_value += PLACE_BONUS * safe_factor
        if len(rest) >= capacity:
            bench_value += PLACE_FULL_REST_BONUS * safe_factor
        elif capacity > 1 and len(rest) >= capacity - 1:
            bench_value += PLACE_NEAR_FULL_REST_BONUS * safe_factor
    elif action.kind == "merge":
        # Community high-score rule and replay evidence agree: fill the board
        # before consolidating. Early merges remove a body/coverage lane and
        # are a common cause of avoidable leaks.
        if len(units) < 8 and horizon >= SAFE_HORIZON:
            bench_value -= EARLY_MERGE_PENALTY_SAFE
        elif len(units) < 10 and horizon >= MID_HORIZON:
            bench_value -= EARLY_MERGE_PENALTY_MID
        else:
            bench_value += MERGE_BONUS
    elif action.kind == "swap":
        bench_value -= 4.0
    if next_items and len(rest_after) >= capacity:
        bench_value -= BENCH_BLOCK_PENALTY * len(next_items)
    if len(units) < 10 and len(rest) >= capacity - 1 and action.kind != "place":
        bench_value -= (
            (DEFER_PLACE_PENALTY if len(rest) >= capacity else 25.0)
            * safe_factor
        )
    if (
        len(units) >= 10
        and len(rest) >= capacity
        and next_items
        and action.kind == "merge"
    ):
        # Board and bench are both full. A same-level merge creates the empty
        # board cell needed to deploy a bench card and reopen a recruit slot.
        bench_value += BENCH_UNLOCK_MERGE_BONUS

    if loss:
        total = -1_000_000_000.0 - danger
    else:
        # Surviving the next few rounds is critical, but once the current
        # formation already has a comfortable buffer, additional horizon
        # should not drown out recruiting and long-term development.
        # Three rounds of buffer is already enough to react to new threats.
        # Beyond that, extra "no-spawn" horizon should barely influence the
        # decision; otherwise the agent perpetually chases the last kill and
        # postpones recruiting/deployment forever.
        horizon_value = (
            min(horizon, HORIZON_CAP) * HORIZON_RATE
            + max(0, horizon - HORIZON_CAP) * HORIZON_TAIL_RATE
        )
        total = (
            horizon_value
            + heal_value * 4.2
            - danger * 24.0
            + coverage * 46.0
            + power_score * 1.65
            + progression * 0.9
            + item_value
            + bench_value
        )
    return Outcome(
        action=action,
        rest_after=rest_after,
        units_after=units_after,
        enemies_after_attack=[_copy_enemy(enemy) for enemy in left],
        enemies_next=next_enemies,
        items_next=next_items,
        killed=killed,
        damage=damage,
        recruits=recruits,
        immediate_loss=loss,
        fixed_horizon=horizon,
        danger=danger,
        heal_value=heal_value,
        kill_value=float(kill_value),
        coverage=coverage,
        formation_power=power_score,
        progression=progression,
        item_value=item_value,
        bench_value=bench_value,
        base_score=total,
        total_score=total,
    )


def enumerate_actions(state: dict[str, Any]) -> list[Action]:
    rest = [dict(card) for card in state.get("rest", [])]
    units = [_copy_unit(unit) for unit in state.get("units", [])]
    occupied = {(unit["row"], unit["col"]): unit for unit in units}
    empty = [(row, col) for row in range(2) for col in range(5) if (row, col) not in occupied]
    actions: list[Action] = []

    # Placement from each available rest card.
    for index, card in enumerate(rest):
        source_slot = int(card.get("slot_index", index))
        source_x = REST_DRAG_X[min(2, source_slot)]
        for row, col in empty:
            actions.append(
                Action(
                    kind="place",
                    label=f"place {card['kind']}L{card.get('level', 1)} -> r{row + 1}c{col + 1}",
                    source_type="rest",
                    source_row=None,
                    source_col=None,
                    source_slot=source_slot,
                    target_row=row,
                    target_col=col,
                    unit_kind=card["kind"],
                    from_xy=(source_x, REST_DRAG_Y),
                    to_xy=(DRAG_X[col], DRAG_Y[row]),
                )
            )

    # Move one deployed unit to any empty cell.
    for unit in units:
        sx, sy = DRAG_X[unit["col"]], DRAG_Y[unit["row"]]
        for row, col in empty:
            actions.append(
                Action(
                    kind="move",
                    label=f"move {unit['kind']}L{unit['level']} r{unit['row'] + 1}c{unit['col'] + 1} -> r{row + 1}c{col + 1}",
                    source_type="unit",
                    source_row=unit["row"],
                    source_col=unit["col"],
                    source_slot=None,
                    target_row=row,
                    target_col=col,
                    unit_kind=unit["kind"],
                    from_xy=(sx, sy),
                    to_xy=(DRAG_X[col], DRAG_Y[row]),
                )
            )

    # Drag onto another deployed unit: merge if identical, otherwise swap.
    for i, source in enumerate(units):
        for j, target in enumerate(units):
            if i == j:
                continue
            if source["kind"] == target["kind"] and source["level"] == target["level"]:
                if target["level"] >= 10:
                    continue
                # Enumerating ordered pairs matters for merges: the destination
                # cell survives; for swaps only i < j avoids duplicates.
                actions.append(
                    Action(
                        kind="merge",
                        label=f"merge {source['kind']}L{source['level']} r{source['row'] + 1}c{source['col'] + 1} -> r{target['row'] + 1}c{target['col'] + 1}",
                        source_type="unit",
                        source_row=source["row"],
                        source_col=source["col"],
                        source_slot=None,
                        target_row=target["row"],
                        target_col=target["col"],
                        unit_kind=source["kind"],
                        from_xy=(DRAG_X[source["col"]], DRAG_Y[source["row"]]),
                        to_xy=(DRAG_X[target["col"]], DRAG_Y[target["row"]]),
                    )
                )
            elif i < j:
                actions.append(
                    Action(
                        kind="swap",
                        label=f"swap {source['kind']}L{source['level']} r{source['row'] + 1}c{source['col'] + 1} <-> {target['kind']}L{target['level']} r{target['row'] + 1}c{target['col'] + 1}",
                        source_type="unit",
                        source_row=source["row"],
                        source_col=source["col"],
                        source_slot=None,
                        target_row=target["row"],
                        target_col=target["col"],
                        unit_kind=source["kind"],
                        from_xy=(DRAG_X[source["col"]], DRAG_Y[source["row"]]),
                        to_xy=(DRAG_X[target["col"]], DRAG_Y[target["row"]]),
                    )
                )
    return actions


def _state_after_outcome(
    state: dict[str, Any], outcome: Outcome
) -> dict[str, Any]:
    return {
        "energy": max(0, int(state.get("energy", 0)) - 1),
        "rest_capacity": _rest_capacity(state),
        "rest": [dict(card) for card in outcome.rest_after],
        "units": [_copy_unit(unit) for unit in outcome.units_after],
        "enemies": [_copy_enemy(enemy) for enemy in outcome.enemies_next],
        "items": [_copy_item(item) for item in outcome.items_next],
    }


def plan(state: dict[str, Any], limit: int = 12) -> tuple[Outcome, list[Outcome]]:
    rest = [dict(card) for card in state.get("rest", [])]
    units = [_copy_unit(unit) for unit in state.get("units", [])]
    enemies = [_copy_enemy(enemy) for enemy in state.get("enemies", [])]
    items = [_copy_item(item) for item in state.get("items", [])]
    actions = enumerate_actions(state)
    if not actions:
        raise ValueError("No legal partner action is available")
    outcomes = [
        _outcome_for(action, state, rest, units, enemies, items) for action in actions
    ]
    outcomes.sort(key=lambda outcome: outcome.base_score, reverse=True)

    if not ENABLE_LOOKAHEAD:
        return outcomes[0], outcomes[:limit]

    # Re-evaluate the strongest one-step candidates with one follow-up turn.
    # This catches oscillating moves and actions that look strong now but leave
    # an easily avoidable loss or a missed recruit on the next turn.
    beam = outcomes[: min(24, len(outcomes))]
    for outcome in beam:
        if outcome.immediate_loss:
            continue
        next_state = _state_after_outcome(state, outcome)
        try:
            next_actions = enumerate_actions(next_state)
            next_outcomes = [
                _outcome_for(
                    action,
                    next_state,
                    next_state["rest"],
                    next_state["units"],
                    next_state["enemies"],
                    next_state["items"],
                )
                for action in next_actions
            ]
            next_best = max(
                (item.total_score for item in next_outcomes),
                default=0.0,
            )
        except (ValueError, StopIteration):
            next_best = 0.0
        outcome.lookahead_score = next_best
        outcome.total_score = outcome.base_score + LOOKAHEAD_WEIGHT * next_best

    beam.sort(key=lambda outcome: outcome.total_score, reverse=True)
    return beam[0], beam[:limit]
