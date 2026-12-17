# 实机操作与恢复

项目与工具：

- 项目：clone 后的仓库根目录（下面用 `$repo` 表示）
- Python：本机 Python 3.10+，先安装 `requirements.txt`
- ADB：`C:\Program Files\Netease\MuMu\nx_device\15.0\shell\adb.exe`
- 设备：`127.0.0.1:16384`
- 识别截图只写项目 `work\` 或 `logs\`，对话中只查看局部/缩小图。

## 导航坐标（1080×1920）

- 游戏主界面右侧“周活动”附近：约 `(1004, 304)`。
- 周活动若停在兑换商店，底部“走江踏浪”页签：约 `(838, 1730)`。
- 活动主页“继续游戏 / 开始一局”：`(540, 1565)`。
- 棋盘左下返回并结算：`(65, 1790)`。
- 火焰符：从 `(965, 1660)` 拖到目标列 `x=(211,380,548,718,889)`、`y≈260`。
- 冰冻符：从 `(965, 1838)` 拖到棋盘中部 `(540, 900)`。

每次导航后重新截图识别，不连续盲点。周活动页面有时直接落在兑换商店。

## 常用命令

```powershell
$repo = (Get-Location).Path
$py = 'python'

# 只读识别
& $py "$repo\zjbot.py" inspect

# 单步 dry-run（不拖牌）
& $py "$repo\zjbot.py" play --max-actions 1

# 通用随机策略长跑
& $py "$repo\zjbot.py" play `
  --execute --allow-sim-mismatch --round-index 1 `
  --online-rollout --chance-weight 0.08 `
  --wave-profile "$repo\data\empirical_wave_profile.json" `
  --max-actions 117 --min-energy 0 --bank-on-stop
```

## 停止与恢复

- 能量到 `--min-energy`：正常停止；`--bank-on-stop` 自动返回入口。
- 能量/伙伴位置不符：停止，不复用本次拖拽；读 `logs\anomaly-action.png` 与最新 `run-*.jsonl`。
- 瞬时 HP 警告：程序自动重抓两次；连续低置信度才停。
- `immediate_loss`、`fixed_horizon=0` 或前瞻必败：不再出牌。满足 `--bank-on-stop` 时先入账。
- 符咒自动评估仅在上面必败状态触发；火焰符清除量/后续余量不足、冰冻后下一手仍不可守时不会使用。
- 当前残盘若已必败且无符咒，不要为了重开而擅自多耗能量；先向用户说明剩余能量会被锁在该局。
