# 博弈算法与对弈主控（成员 B）

## 1. 职责

B 负责博弈算法、对弈规则、对弈主程序与状态机、模块整合、异常处理、
第一版命令行界面，以及无硬件时的模拟与端到端回归测试。

## 2. 目录归属

```
game_ai/           # 规则、评估、搜索
controller/        # 状态机、主控、异常
ui/                # 命令行界面
main.py            # 程序入口
simulation/        # B 的整合测试替身（MockVision/MockRobot）
config/game.yaml   # 算法与主控配置
tests/test_game.py / test_controller.py / test_integration.py
docs/game.md       # 本文档
```

## 3. 算法方案

自研实现，**无第三方五子棋库，无开源许可证风险**（满足许可证检查要求）：

- **规则** `game_ai/rules.py`：自由规则（无禁手），任意方向连五即胜，
  支持越界/占用校验、和棋判定。
- **评估** `game_ai/evaluation.py`：对行/列/两条对角线共 88 条线段做
  连子与两端开闭统计，映射为棋型分值（成五 > 活四 > 冲四 > 活三 > 眠三 > …）。
  己方分减去对手分即局面评估。
- **搜索** `game_ai/search.py`：迭代加深 + Alpha-Beta 剪枝（Negamax），
  候选点限制在已有棋子周围距离 ≤ 2，配合时间上限与直接取胜/必防的快速判断。
  对外接口 `choose_move(board, player) -> Move | None`，实现 `common.interfaces.GameEngine`。

第一版局限（后续可增强）：只识别“连续”棋型，未识别跳四等隔断棋型；
评估为纯启发式，无开局库。

## 4. 主控流程

对应 `docs/team_plan.md` 4.3 状态机。主控维护逻辑棋局与回合：

1. 真人落子：合法性校验 → 视觉复检（只接受单个合法新增棋子，多处变化/遮挡拒绝）。
2. 机器人落子：`choose_move` 决策 → `place` 执行（`ExecutionResult.ok` 判定）→ 视觉复检。
3. 复检不一致、执行失败、超时等异常 → 进入 `PAUSED`，人工确认后恢复（重新同步棋局）。

## 5. 接口

- 主接口：`choose_move(board, player) -> Move | None`（实现 `common.interfaces.GameEngine`）。
- 主控调用 A 的 `Vision.observe()`、C 的 `Robot.place(move)` 与 `Robot.get_status()`。
- 公共数据结构见 `common/models.py`，接口契约见 `common/interfaces.py`。
- `simulation/` 是 B 为无硬件联调维护的替身，区别于 C 的 `robot/mock_robot.py`
  （后者用于 C 的标定测试，不维护棋盘、不驱动视觉复检）。

## 6. 运行

```bash
# 真人(黑) vs 机器人(白)，Mock 硬件演示
python main.py

# 机器人执黑先手
python main.py --human white

# 机器人自对弈
python main.py --selfplay

# 使用真实 vision/robot（A/C 实现后）
python main.py --no-mock
```

## 7. 测试

```bash
python -m pytest tests/test_game.py tests/test_controller.py tests/test_integration.py
```

覆盖：胜负判定（横/竖/斜/超五连）、合法性、满盘、非法输入；评估对称性与活四识别；
搜索的必胜/必防/空盘/满盘/不占用；状态机合法转移；真人落子复检（成功/占用/不一致/多处变化）；
机器人落子成功与失败；端到端完整对弈闭环。
