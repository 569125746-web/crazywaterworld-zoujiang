---
name: crazywaterworld-zoujiang
description: 操作、诊断或改进 MuMu 模拟器中的《疯狂水世界·走江踏浪》：识别当前棋盘、离线验证策略并安全执行实机对局。仅用于用户明确提到该游戏或本地自动助手时；不用于其他游戏、购买或领奖。
---

# 疯狂水世界·走江踏浪

仓库根目录即本地项目。下面的 `$repo` 表示 clone 后的仓库根目录。它通过 MuMu ADB 截图、规则求解和普通触摸操作运行，不把截图上传到远端。

开工前按任务读取相关参考：

- 实机导航、命令和异常恢复：读 `references/operations.md`。
- 修改识别/战斗模型或排查预测差异：读 `references/combat-rules.md`。
- 修改策略、跑离线基准或扩展日志：读 `references/development.md`。

## 不能破坏的边界

- 每局新局的出怪列、HP、数量和道具位置都会变化。固定 `waves_*.json` 只能回放同一局；新局不得用 `--forecast-schedule`，只能使用实时画面和随机波次策略。
- 先只读 `inspect`，局面不确定先 dry-run。只有用户已授权实机操作时才用 `--execute`。
- 不购买能量、钻石或战令，不领奖励。符咒默认不用；只有所有伙伴操作已证明必败，且 `evaluate_emergency` 达到生存门槛时才允许自动使用。
- 拖拽后的能量/伙伴位置不符、识别持续低置信度、ADB 触摸超时：立即停。只读截图可重试，触摸/拖拽绝不自动重放。
- 长跑保持一个连续进程，用 `--max-actions` 有界运行；只在阶段节点、异常或结束时汇报，避免逐步把整屏图片塞进对话。
- 实机停止时保留能量并回入口入账；离线调优不消耗游戏资源。

## 标准实机流程

先安装 `requirements.txt`，可把 `$py` 换成本机 Python：

```powershell
$repo = (Get-Location).Path
$py = 'python'
& $py "$repo\zjbot.py" inspect
```

确认在活动主页后，新局推荐入口（`--round-index 1`）：

```powershell
& $py "$repo\zjbot.py" play `
  --execute --allow-sim-mismatch --enter --round-index 1 `
  --online-rollout --chance-weight 0.08 `
  --wave-profile "$repo\data\empirical_wave_profile.json" `
  --max-actions 117 --min-energy 0 --bank-on-stop `
  --auto-emergency-items --fire-available 0 --freeze-available 0
```

符咒可用次数必须按当前画面实际数量传入，不能沿用旧局。恢复残局时 `--round-index` 必须是下一回合编号。

结束时依据控制台 summary 和日志汇报实际行动数、剩余能量、本局/累计积分、漏道具和异常；不要声称固定波次的模拟分数是实机预测。
