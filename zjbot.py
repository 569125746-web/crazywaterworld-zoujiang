#!/usr/bin/env python3
"""Local high-speed assistant for 疯狂水世界 · 走江踏浪.

Examples:
  python zjbot.py inspect
  python zjbot.py plan
  python zjbot.py play --execute --max-actions 3 --enter --bank-on-stop
  python zjbot.py play --execute --max-actions 500 --min-energy 0 --enter --bank-on-stop

Only ordinary touch events are sent. The program never opens the shop, buys
energy, claims rewards, or uses fire/freeze talismans.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.device import Device
from app.emergency import evaluate_emergency
from app.forecast import load_wave_schedule, plan_with_forecast
from app.online_rollout import plan_with_online_rollout
from app.policy import Outcome, plan
from app.vision import GameState, Glyphs, RecognitionError, game_probability, recognize
from app.wave_profile import load_profile


ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates" / "glyphs.npz"
DEFAULT_LOG_DIR = ROOT / "logs"


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def state_signature(state: GameState) -> tuple[Any, ...]:
    return (
        state.energy,
        tuple(sorted((e["kind"], e["row"], e["hp"], tuple(e["cols"])) for e in state.enemies)),
        tuple(sorted((u["kind"], u["level"], u["row"], u["col"]) for u in state.units)),
        tuple(sorted((i["kind"], i["row"], i["col"]) for i in state.items)),
        tuple(sorted((r["slot_index"], r["kind"], r.get("level", 1)) for r in state.rest)),
        state.rest_capacity,
    )


def unit_counter(units: list[dict[str, Any]]) -> Counter:
    return Counter(
        (u["kind"], int(u["level"]), int(u["row"]), int(u["col"])) for u in units
    )


def enemy_counter(enemies: list[dict[str, Any]]) -> Counter:
    return Counter(
        (e["kind"], int(e["row"]), int(e["hp"]), tuple(e["cols"]))
        for e in enemies
    )


def rest_counter(rest: list[dict[str, Any]]) -> Counter:
    return Counter((r["slot_index"], r["kind"], int(r.get("level", 1))) for r in rest)


def item_counter(items: list[dict[str, Any]]) -> Counter:
    return Counter((item["kind"], int(item["row"]), int(item["col"])) for item in items)


def save_debug_frame(rgb: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


class JsonlLog:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = directory / f"run-{stamp}.jsonl"
        self.handle = self.path.open("a", encoding="utf-8")

    def write(self, event: str, **payload: Any) -> None:
        row = {"time": now_text(), "event": event, **payload}
        self.handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def capture_state(
    device: Device, glyphs: Glyphs
) -> tuple[np.ndarray, GameState | None, float, float]:
    rgb, capture_seconds = device.capture_rgb()
    started = time.perf_counter()
    try:
        state = recognize(rgb, glyphs=glyphs)
    except RecognitionError:
        state = None
    recognize_seconds = time.perf_counter() - started
    return rgb, state, capture_seconds, recognize_seconds


def print_plan(outcome: Outcome, alternatives: list[Outcome]) -> None:
    print(
        f"PLAN {outcome.action.label} | score={outcome.total_score:.1f} "
        f"horizon={outcome.fixed_horizon} dmg={outcome.damage} "
        f"kills={outcome.kill_value:.0f} recruits={len(outcome.recruits)} "
        f"item={outcome.item_value:.0f} bench={outcome.bench_value:.0f} "
        f"next={outcome.lookahead_score:.0f}"
    )
    for index, item in enumerate(alternatives[:4], 1):
        print(
            f"  {index}. {item.total_score:8.1f} H{item.fixed_horizon:2} "
            f"dmg{item.damage:3}  {item.action.label}"
        )


def command_inspect(args: argparse.Namespace) -> int:
    glyphs = Glyphs(args.templates)
    if args.image:
        rgb = np.asarray(Image.open(args.image).convert("RGB"))
        state = recognize(rgb, glyphs=glyphs)
        print(json.dumps(state.to_dict(), ensure_ascii=False, indent=2))
        return 0
    device = Device(args.adb, args.serial)
    rgb, state, capture_seconds, recognize_seconds = capture_state(device, glyphs)
    probability = game_probability(rgb.astype(np.int16))
    if state is None:
        print(
            json.dumps(
                {
                    "mode": "non_game_or_transition",
                    "game_probability": round(probability, 3),
                    "capture_seconds": round(capture_seconds, 3),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(json.dumps(state.to_dict(), ensure_ascii=False, indent=2))
        print(
            f"timing capture={capture_seconds:.3f}s recognize={recognize_seconds:.3f}s",
            file=sys.stderr,
        )
    return 0


def command_plan(args: argparse.Namespace) -> int:
    glyphs = Glyphs(args.templates)
    if args.image:
        state = recognize(args.image, glyphs=glyphs)
    else:
        device = Device(args.adb, args.serial)
        _rgb, state, _capture_seconds, _recognize_seconds = capture_state(device, glyphs)
        if state is None:
            print("当前不在游戏棋盘上。")
            return 2
    best, alternatives = plan(state.to_dict(), limit=args.limit)
    print(json.dumps(state.to_dict(), ensure_ascii=False))
    print_plan(best, alternatives)
    return 0


def wait_for_game(
    device: Device, glyphs: Glyphs, timeout: float
) -> tuple[np.ndarray, GameState]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        rgb, state, _capture, _recognize = capture_state(device, glyphs)
        if state is not None:
            return rgb, state
        time.sleep(0.25)
    raise RuntimeError("Timed out waiting for the game board")


def command_play(args: argparse.Namespace) -> int:
    glyphs = Glyphs(args.templates)
    device = Device(args.adb, args.serial)
    log = JsonlLog(args.log_dir)
    action_count = 0
    placement_count = 0
    recruit_count = 0
    lost_item_count = 0
    fire_used_count = 0
    freeze_used_count = 0
    started = time.time()
    fire_available = args.fire_available
    freeze_available = args.freeze_available
    frozen_this_turn = False
    forecast_waves = (
        load_wave_schedule(args.forecast_schedule)
        if args.forecast_schedule
        else None
    )
    current_round = args.round_index
    wave_profile = (
        load_profile(args.wave_profile)
        if args.online_rollout and args.wave_profile
        else None
    )
    raw, state, capture_s, recognize_s = capture_state(device, glyphs)
    if state is None:
        if args.enter:
            print("[enter] 点击继续/开始游戏，等待棋盘…", flush=True)
            device.enter_or_continue()
            raw, state = wait_for_game(device, glyphs, timeout=8.0)
        else:
            print("当前不在棋盘上；如已在活动入口，添加 --enter 自动点击继续/开始。")
            log.close()
            return 2
    print(
        f"[start] 能量={state.energy} 敌人={len(state.enemies)} 伙伴={len(state.units)} "
        f"待命={len(state.rest)} 容量={state.rest_capacity} 截图={capture_s:.2f}s 识别={recognize_s:.2f}s",
        flush=True,
    )
    log.write("start", state=state.to_dict(), capture_s=capture_s, recognize_s=recognize_s)

    while True:
        if action_count >= args.max_actions:
            print(f"[stop] 达到本次动作上限 {args.max_actions}", flush=True)
            break
        if state.energy <= args.min_energy:
            print(
                f"[stop] 当前能量 {state.energy}，已到保留线 {args.min_energy}",
                flush=True,
            )
            break
        if state.warnings:
            serious = [w for w in state.warnings if "uncertain" in w]
            if serious:
                # HP digits can briefly overlap attack/advance effects. Keep
                # the safety veto, but do not stop on one transient frame:
                # re-capture up to twice and require the warning to persist.
                trace = [serious]
                for retry in range(2):
                    time.sleep(0.25)
                    new_raw, new_state, new_capture_s, new_recognize_s = capture_state(
                        device, glyphs
                    )
                    log.write(
                        "recognition_retry",
                        attempt=retry + 1,
                        warnings=new_state.warnings if new_state else None,
                        recognized=new_state is not None,
                    )
                    if new_state is not None:
                        raw, state = new_raw, new_state
                        capture_s, recognize_s = new_capture_s, new_recognize_s
                        serious = [w for w in state.warnings if "uncertain" in w]
                        trace.append(serious)
                        if not serious:
                            print("[retry] 瞬时识别警告已消失，继续。", flush=True)
                            break
                if serious:
                    print(f"[pause] 识别低置信度，不冒险操作：{serious}", flush=True)
                    save_debug_frame(raw, args.log_dir / "anomaly-recognition.png")
                    log.write(
                        "pause_recognition",
                        warnings=serious,
                        trace=trace,
                        state=state.to_dict(),
                    )
                    return 3

        before = state
        state_dict = state.to_dict()
        if frozen_this_turn:
            state_dict["frozen"] = True
        forecast_path: list[str] = []
        if forecast_waves is not None:
            best, _forecast_value, forecast_path = plan_with_forecast(
                state_dict,
                forecast_waves,
                current_round,
                depth=args.forecast_depth,
                beam_width=args.forecast_beam,
            )
            alternatives = [best]
        elif args.online_rollout:
            best, _future_value = plan_with_online_rollout(
                state_dict,
                current_round,
                chance_weight=args.chance_weight,
                candidate_limit=args.online_candidates,
                profile=wave_profile,
            )
            forecast_path = [best.action.label]
            alternatives = [best]
        else:
            best, alternatives = plan(state_dict, limit=8)
        print_plan(best, alternatives)
        doomed = (
            best.immediate_loss
            or best.fixed_horizon == 0
            or best.lookahead_score <= -500_000_000
        )
        if doomed:
            emergency = None
            if args.auto_emergency_items:
                emergency = evaluate_emergency(
                    state_dict,
                    fire_available,
                    freeze_available,
                    min_fire_horizon=args.min_fire_horizon,
                    min_freeze_horizon=args.min_freeze_horizon,
                )
            if emergency is not None and args.execute:
                print(
                    f"[emergency] 必须使用{('火焰符' if emergency.kind == 'fire' else '冰冻符')}："
                    f"{emergency.reason}",
                    flush=True,
                )
                log.write(
                    "emergency_decision",
                    decision=emergency.to_dict(),
                    fire_available=fire_available,
                    freeze_available=freeze_available,
                )
                if emergency.kind == "fire":
                    column = int(emergency.column or 0)
                    device.use_fire(column)
                    fire_available -= 1
                    fire_used_count += 1
                    time.sleep(0.85)
                    new_raw, new_state, _cap, _rec = capture_state(device, glyphs)
                    expected_enemies = enemy_counter(
                        [
                            enemy
                            for enemy in state.enemies
                            if column not in enemy["cols"]
                        ]
                    )
                    if (
                        new_state is None
                        or new_state.energy != state.energy
                        or enemy_counter(new_state.enemies) != expected_enemies
                    ):
                        print(
                            "[PAUSE] 火焰符效果与预期不符，已停止。",
                            flush=True,
                        )
                        log.write(
                            "emergency_mismatch",
                            kind="fire",
                            column=column,
                            observed=new_state.to_dict() if new_state else None,
                        )
                        return 8
                    raw, state = new_raw, new_state
                    frozen_this_turn = False
                    log.write(
                        "emergency_result",
                        kind="fire",
                        column=column,
                        score_removed=emergency.removed_hp,
                        observed=state.to_dict(),
                    )
                    continue

                before_blue = int(
                    (
                        (raw[:, :, 2] > 150)
                        & (raw[:, :, 2].astype(np.int16) > raw[:, :, 0].astype(np.int16) + 30)
                    )[90:1150, 60:1020].sum()
                )
                device.use_freeze()
                freeze_available -= 1
                freeze_used_count += 1
                time.sleep(0.80)
                new_raw, new_state, _cap, _rec = capture_state(device, glyphs)
                after_blue = int(
                    (
                        (new_raw[:, :, 2] > 150)
                        & (new_raw[:, :, 2].astype(np.int16) > new_raw[:, :, 0].astype(np.int16) + 30)
                    )[90:1150, 60:1020].sum()
                )
                if (
                    new_state is None
                    or new_state.energy != state.energy
                    or after_blue - before_blue < 12000
                ):
                    print(
                        "[PAUSE] 冰冻符效果未被画面确认，已停止。",
                        flush=True,
                    )
                    log.write(
                        "emergency_mismatch",
                        kind="freeze",
                        blue_before=before_blue,
                        blue_after=after_blue,
                        observed=new_state.to_dict() if new_state else None,
                    )
                    return 8
                raw, state = new_raw, new_state
                frozen_this_turn = True
                log.write(
                    "emergency_result",
                    kind="freeze",
                    blue_before=before_blue,
                    blue_after=after_blue,
                    observed=state.to_dict(),
                )
                continue
            print(
                "[PAUSE] 当前或下一回合已无可行防守路径；不会自动送掉本局，"
                "当前也未满足自动使用符咒的必要性门槛。",
                flush=True,
            )
            save_debug_frame(raw, args.log_dir / "anomaly-forced-loss.png")
            log.write(
                "pause_forced_loss",
                state=before.to_dict(),
                best_action=best.action.to_dict(),
                alternatives=[item.action.to_dict() for item in alternatives],
            )
            if args.bank_on_stop and action_count > 0:
                device.back_to_lobby()
                time.sleep(0.35)
                lobby_raw, _cap = device.capture_rgb()
                lobby_probability = game_probability(lobby_raw.astype(np.int16))
                print(
                    f"[bank] 必败暂停前已返回入口入账，棋盘概率={lobby_probability:.3f}",
                    flush=True,
                )
                log.write("banked", lobby_probability=lobby_probability)
            return 7
        log.write(
            "decision",
            state=before.to_dict(),
            action=best.action.to_dict(),
            expected={
                "units": best.units_after,
                "enemies_next": best.enemies_next,
                "items_next": best.items_next,
                "rest": best.rest_after,
                "damage": best.damage,
                "kills": best.killed,
                "recruits": best.recruits,
                "item_value": best.item_value,
                "bench_value": best.bench_value,
                "base_score": best.base_score,
                "lookahead_score": best.lookahead_score,
                "total_score": best.total_score,
                "fixed_horizon": best.fixed_horizon,
                "forecast_path": forecast_path,
            },
        )
        if not args.execute:
            print("[dry-run] 未发送触摸操作。确认后添加 --execute。", flush=True)
            break

        action = best.action
        input_started = time.perf_counter()
        swipe_seconds = device.swipe(
            action.from_xy[0],
            action.from_xy[1],
            action.to_xy[0],
            action.to_xy[1],
            args.drag_ms,
        )
        action_started = time.time()
        # The raw capture is taken after this delay; it doubles as the wait for
        # attack animations, enemy advance, and the next recruitment wave.
        time.sleep(max(0.0, args.settle_delay))
        observed = None
        observed_rgb = None
        verification_polls = 0
        sim_enemy_ok = False
        rest_expected_ok = False
        items_expected_ok = False
        last_cap_s = 0.0
        last_rec_s = 0.0
        poll_trace: list[dict[str, Any]] = []
        for attempt in range(4):
            verification_polls += 1
            observed_rgb, observed, cap_s, rec_s = capture_state(device, glyphs)
            last_cap_s, last_rec_s = cap_s, rec_s
            if observed is None:
                poll_trace.append({"attempt": attempt + 1, "recognized": False})
                time.sleep(0.18)
                continue
            units_ok = unit_counter(observed.units) == unit_counter(best.units_after)
            energy_delta = before.energy - observed.energy
            sim_enemy_ok = not (
                enemy_counter(best.enemies_next) - enemy_counter(observed.enemies)
            )
            rest_expected_ok = rest_counter(observed.rest) == rest_counter(best.rest_after)
            items_expected_ok = not (
                item_counter(best.items_next) - item_counter(observed.items)
            )
            poll_trace.append(
                {
                    "attempt": attempt + 1,
                    "recognized": True,
                    "units_ok": units_ok,
                    "enemy_ok": sim_enemy_ok,
                    "rest_ok": rest_expected_ok,
                    "items_ok": items_expected_ok,
                    "enemies_seen": len(observed.enemies),
                    "energy": observed.energy,
                    "energy_delta": energy_delta,
                }
            )
            action_confirmed = units_ok and energy_delta in (1, 0)
            if (
                action_confirmed
                and sim_enemy_ok
                and rest_expected_ok
                and items_expected_ok
            ):
                # If the action cleared the board, make one extra observation
                # after the next wave/render settles. Otherwise a transient
                # pre-spawn frame could be mistaken for a complete turn.
                if not best.enemies_next:
                    time.sleep(0.22)
                    observed_rgb, observed2, cap_s2, rec_s2 = capture_state(device, glyphs)
                    last_cap_s, last_rec_s = cap_s2, rec_s2
                    verification_polls += 1
                    if observed2 is not None:
                        observed = observed2
                break
            if action_confirmed and attempt >= 1:
                # The input is already confirmed by units and energy. Record a
                # persistent forecast difference without wasting six captures;
                # the caller decides whether simulation mismatches are allowed.
                break
            if not units_ok:
                time.sleep(0.16)
            else:
                time.sleep(0.20)
        elapsed = time.perf_counter() - input_started
        if observed is None or unit_counter(observed.units) != unit_counter(best.units_after):
            print(
                "[PAUSE] 操作后的伙伴位置与预期不符，已停止，不会盲目重试。",
                flush=True,
            )
            save_debug_frame(
                observed_rgb if observed_rgb is not None else raw,
                args.log_dir / "anomaly-action.png",
            )
            log.write(
                "pause_action_mismatch",
                action=action.to_dict(),
                expected_units=best.units_after,
                observed=observed.to_dict() if observed else None,
            )
            return 4

        energy_delta = before.energy - observed.energy
        sim_enemy_ok = not (enemy_counter(best.enemies_next) - enemy_counter(observed.enemies))
        rest_expected_ok = rest_counter(observed.rest) == rest_counter(best.rest_after)
        items_expected_ok = not (
            item_counter(best.items_next) - item_counter(observed.items)
        )
        timing_record = {
            "action_index": action_count + 1,
            "action_started_unix": action_started,
            "swipe_s": round(swipe_seconds, 3),
            "poll_s": round(elapsed, 3),
            "capture_s": round(last_cap_s, 3),
            "recognize_s": round(last_rec_s, 3),
            "polls": verification_polls,
            "poll_trace": poll_trace,
            "energy_before": before.energy,
            "energy_after": observed.energy,
            "energy_delta": energy_delta,
            "sim_enemy_ok": sim_enemy_ok,
            "rest_expected_ok": rest_expected_ok,
            "items_expected_ok": items_expected_ok,
            "observed": observed.to_dict(),
        }
        log.write("result", **timing_record)
        if energy_delta not in (1, 0):
            print(
                f"[PAUSE] 能量变化异常：{before.energy} -> {observed.energy}",
                flush=True,
            )
            save_debug_frame(observed_rgb, args.log_dir / "anomaly-energy.png")
            return 5
        action_count += 1
        if action.kind == "place":
            placement_count += 1
        recruit_count += len(best.recruits)
        disappearing_last_row = sum(
            1
            for item in before.items
            if int(item["row"]) == 6 and item not in best.items_next
        )
        lost_item_count += max(0, disappearing_last_row - len(best.recruits))
        current_round += 1
        print(
            f"  -> 能量 {before.energy}->{observed.energy} 分≈{int(best.kill_value)} "
            f"验算={'OK' if sim_enemy_ok else 'DIFF'} 总耗时 {elapsed:.2f}s",
            flush=True,
        )
        if not sim_enemy_ok or not rest_expected_ok or not items_expected_ok:
            print(
                f"[warn] 模型预测与画面有差异 enemy_ok={sim_enemy_ok} "
                f"rest_ok={rest_expected_ok} items_ok={items_expected_ok}",
                flush=True,
            )
            log.write(
                "simulation_mismatch",
                action=action.to_dict(),
                expected_enemies=best.enemies_next,
                observed_enemies=observed.enemies,
                expected_rest=best.rest_after,
                observed_rest=observed.rest,
                expected_items=best.items_next,
                observed_items=observed.items,
            )
            save_debug_frame(observed_rgb, args.log_dir / "simulation-mismatch.png")
            if not args.allow_sim_mismatch:
                print("[pause] 求解器模型校验失败，已停止。", flush=True)
                return 6
        raw, state = observed_rgb, observed
        frozen_this_turn = False

    total = time.time() - started
    summary = {
        "actions": action_count,
        "seconds": round(total, 2),
        "seconds_per_action": round(total / action_count, 2) if action_count else None,
        "last_energy": state.energy,
        "placements": placement_count,
        "recruited": recruit_count,
        "lost_items": lost_item_count,
        "fire_used": fire_used_count,
        "freeze_used": freeze_used_count,
        "log": str(log.path),
    }
    print("[summary] " + json.dumps(summary, ensure_ascii=False), flush=True)
    log.write("stop", **summary)
    if args.bank_on_stop and action_count > 0:
        device.back_to_lobby()
        time.sleep(0.35)
        lobby_rgb, _cap = device.capture_rgb()
        probability = game_probability(lobby_rgb.astype(np.int16))
        print(f"[bank] 返回入口并已入账，棋盘概率={probability:.3f}", flush=True)
        log.write("banked", lobby_probability=probability)
    log.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="走江踏浪本地自动助手")
    parser.add_argument("--templates", type=Path, default=TEMPLATES)
    parser.add_argument("--adb", type=Path, default=Device.DEFAULT_ADB if hasattr(Device, "DEFAULT_ADB") else Path(r"C:\Program Files\Netease\MuMu\nx_device\15.0\shell\adb.exe"))
    parser.add_argument("--serial", default="127.0.0.1:16384")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="识别一帧画面")
    inspect.add_argument("image", nargs="?")
    inspect.set_defaults(func=command_inspect)

    planning = sub.add_parser("plan", help="只输出下一步方案，不操作")
    planning.add_argument("image", nargs="?")
    planning.add_argument("--limit", type=int, default=8)
    planning.set_defaults(func=command_plan)

    play = sub.add_parser("play", help="持续决策；默认 dry-run")
    play.add_argument("--execute", action="store_true", help="真正发送触摸操作")
    play.add_argument("--enter", action="store_true", help="在活动入口自动点击继续/开始")
    play.add_argument("--max-actions", type=int, default=1)
    play.add_argument("--min-energy", type=int, default=0)
    play.add_argument("--drag-ms", type=int, default=350)
    # With MuMu's raw screenshot transport, 0.85 s still captured the brief
    # pre-spawn frame and forced a second ~1 s round trip. 1.20 s lands after
    # the new wave is rendered, cutting sustained turn time substantially.
    play.add_argument("--settle-delay", type=float, default=1.20)
    play.add_argument("--allow-sim-mismatch", action="store_true")
    play.add_argument(
        "--forecast-schedule",
        type=Path,
        default=None,
        help="仅用于同一随机局回放/离线基准的已知波次 JSON；不适用于新局",
    )
    play.add_argument("--forecast-depth", type=int, default=4)
    play.add_argument("--forecast-beam", type=int, default=8)
    play.add_argument("--round-index", type=int, default=1)
    play.add_argument(
        "--online-rollout",
        action="store_true",
        help="用下一波任意列覆盖场景修正通用策略（每局随机时推荐）",
    )
    play.add_argument("--chance-weight", type=float, default=0.08)
    play.add_argument("--online-candidates", type=int, default=16)
    play.add_argument("--wave-profile", type=Path, default=None)
    play.add_argument(
        "--auto-emergency-items",
        action="store_true",
        help="仅在所有伙伴操作都立即必败时，经后续局面评估后自动使用符咒",
    )
    play.add_argument("--fire-available", type=int, default=0)
    play.add_argument("--freeze-available", type=int, default=0)
    play.add_argument("--min-fire-horizon", type=int, default=6)
    play.add_argument("--min-freeze-horizon", type=int, default=3)
    play.add_argument("--bank-on-stop", action="store_true")
    play.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    play.set_defaults(func=command_play)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
