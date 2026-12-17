# 走江踏浪本地自动助手

本地通过 MuMu 自带 ADB 读取 1080×1920 原始截图、识别棋盘并发送普通触摸操作。
它不上传截图，也不调用远程 OCR 或模型接口，因此不会再把整屏图片堆进聊天上下文。

## 已固定的战斗规则

- 每回合只能放置、移动、合成或交换一名伙伴，随后所有伙伴结算一次。
- 李追远（短灰发、持黄色符）牌面显示的是整次攻击总力：1、2、4、8……
  合成两个相同数字会翻倍。配置里的 `power` 是总伤害，`bulletCount`
  是分成的符纸数量；例如牌面 4 为 2 张 × 2 点，总伤害 4。
- 李追远的符纸会命中同列里距离阵线最近的阻挡物；敌人和血瓷瓶/追远密卷
  一起按行号竞争，只有物品不比最近敌人更远时才会先收物品。
- 秦璃（蓝发）每道闪电伤害自己所在列的全部敌人。
- 大怪占相邻两列，两列中的秦璃都能攻击它，李追远也按所在列参与。
- 上阵区从底行向上结算；当前解算在 24 回连续实机与 38 回历史回放中
  全部一致。

## 安全边界

- 不会购买能量、钻石或战令，不会领取奖励。
- 默认不会自动使用火焰符或冰冻符；显式传入
  `--auto-emergency-items --fire-available N --freeze-available N` 后，也只在
  所有普通操作都立即必败、且后续局面评估通过生存余量门槛时才使用。
- 如果所有合法伙伴操作都会失守，程序立即暂停，不会自动送掉本局。
- 每次输入后至少核对能量与伙伴位置；不符立即暂停。
- 瞬时血量识别警告会自动重抓两次；只有连续低置信度才暂停。
- 默认对敌人、物品、休息区也做严格验算；实测稳定后可加
  `--allow-sim-mismatch`，此时仍要求能量与伙伴位置正确，并继续记录差异。

## 使用

安装依赖（Python 3.10+）：

```powershell
python -m pip install -r requirements.txt
```

先让游戏停在“走江踏浪”活动主页，再运行：

```powershell
$repo = (Get-Location).Path
$py = 'python'

# 只识别，不操作
& $py "$repo\zjbot.py" inspect

# 只计算一步，不操作
& $py "$repo\zjbot.py" play --max-actions 1

# 从活动主页进入并执行，最多 500 步，结束返回入口入账
& $py "$repo\zjbot.py" play `
    --execute --enter --max-actions 500 --min-energy 0 --bank-on-stop `
    --auto-emergency-items --fire-available 0 --freeze-available 0
```

登录、补充能量饮料、购买战令等涉及账号资源的行为保持人工操作。

## Codex Skill

仓库内附可复用 Skill：`skills/crazywaterworld-zoujiang`。复制到 Codex 的用户
Skill 目录后，可用 `$crazywaterworld-zoujiang` 调用：

```powershell
Copy-Item -Recurse skills\crazywaterworld-zoujiang "$env:USERPROFILE\.codex\skills\"
```

## 新局通用命令

```powershell
$repo = (Get-Location).Path
& $py "$repo\zjbot.py" play `
    --execute --allow-sim-mismatch `
    --online-rollout --chance-weight 0.08 --round-index 1 `
    --wave-profile "$repo\data\empirical_wave_profile.json" `
    --max-actions 117 --min-energy 0 --bank-on-stop `
    --auto-emergency-items --fire-available 0 --freeze-available 0
```

**每局随机种子不同，出怪列、HP 和道具位置都会变化。**
`waves_fresh117.json` 与该局的 `--forecast-schedule` 只用于回放同一局或离线
基准，不能用来预测另一局新局的出怪位置。实机通用策略依靠当前画面重新识别，
不依赖固定波次。`--online-rollout` 对下一波“可能从任意列出现”的确定性场景
做小幅期望修正，不需要固定随机种子；`--wave-profile` 提供两局真实新局统计的
小怪数量、HP、大怪概率和 HP，未覆盖回合自动退回保守公式。

## 回归检查

```powershell
$env:PYTHONPATH = (Get-Location).Path
& $py tools\replay_selftest.py
```

离线 74 回合基准的理论最高分是 3768，已知波次的束搜索适合作为策略对比，
但固定波次分数不代表新局实际得分。

- 通用策略在两局真实新局基准：第一局 71 回合/3502 分，第二局 42 回合/
  1822 分（实机 1836）。
- 开启在线列覆盖修正后：第一局提升至 74 回合/3661 分，第二局保持
  42 回合/1822 分，两局均为 0 漏道具。
- 留一法（只用另一局建模）测试结果相同：第二局保持 42/1822，第一局提升至
  74/3661，说明经验随机波次模型不是单局硬编码。
