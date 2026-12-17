# 开发、回归与离线基准

## 文件职责

- `app/vision.py`：固定布局 RGB 识别；模板在 `templates/glyphs.npz`。
- `app/policy.py`：动作枚举、攻击/推进模拟、局面评分、一步前瞻。
- `app/online_rollout.py`：对下一波不同列做确定性随机覆盖修正。
- `app/wave_profile.py`：经验随机波次分布和场景生成。
- `app/emergency.py`：仅必败时评估火焰/冰冻是否有必要。
- `app/device.py`：MuMu ADB；只读截图可重试，触摸不自动重放。
- `app/offline_bench.py`：用日志中的真实初始状态和波次重放策略。
- `app/forecast.py`：固定波次滚动束搜索，只作同局/离线研究。
- `zjbot.py`：CLI、实机验证、暂停、入账和日志。

不要用实机能量调参数。先改规则/评分，再跑离线基准，最后才实机小规模验证。

## 必须运行的回归

```powershell
$repo = (Get-Location).Path
$py = 'python'
& $py -m py_compile "$repo\zjbot.py"
& $py "$repo\tools\replay_selftest.py"
```

`current_replay` 必须 24/24，`history_replay` 必须 38/38；退化时先查识别字段、目标选择、大怪双列、牌面攻击映射、结算顺序。

## 离线基准

真实新局日志：`logs\run-20261217-132649.jsonl`（74 回合）与
`run-20261217-134256.jsonl + run-20261217-134341.jsonl`（42 回合）。

- 74 回合总出怪 HP 808，理论最高分 3768。
- 通用策略两局基线：71 回合/3502，42 回合/1822（实机 1836）。
- 在线随机覆盖权重 0.08：第一局 74/3661，第二局 42/1822，两局 0 漏道具。
- 生成/更新经验分布：

```powershell
& $py "$repo\tools\build_wave_profile.py" `
  --run "$repo\logs\run-20261217-132649.jsonl" `
  --run "$repo\logs\run-20261217-134256.jsonl,$repo\logs\run-20261217-134341.jsonl" `
  --output "$repo\data\empirical_wave_profile.json"
```

每新增一局真实新局，优先更新 profile 并做留一法验证；不要把单局列位置写入通用规则。

## 修改后的报告

说明修正了哪条事实/策略、哪组离线指标变化、哪些实机停局原因被覆盖，以及剩余风险。固定波次束搜索的高分只能称为压力测试，不能当作新局预测。
