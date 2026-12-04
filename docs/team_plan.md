# 五子棋机器人｜三人任务分工与代码协作规范

> 适用范围：视觉与软件组三人协作。本文可直接放在共享 Git 仓库根目录，作为 `README.md` 或 `docs/team_plan.md`。

## 1. 项目目标与技术方案

实现真人与机器人交替进行五子棋对弈：固定摄像头识别棋局，博弈算法计算机器人下一步，空间定位模块将落子行列转换为机械臂目标位姿，机械控制组执行吸取、搬运和落子，视觉再次确认落子结果。

- 机械臂：JAKA Zu 7（沿用现有机械方案）。
- 相机：安装在独立支架上，不随机械臂运动，采用 Eye-to-Hand（眼在手外）方案。
- 棋盘：按 15×15 交叉点设计，实际规格以现场测量为准。
- 末端执行器：真空吸盘；底层运动、吸盘及安全控制由机械控制组负责。
- 软件：Python、OpenCV、NumPy，机械臂通信使用与现场控制器匹配的 JAKA SDK。
- 第一版优先固定棋盘、固定相机、稳定光照；不强制使用 YOLO、ROS 2 或复杂三维重建。

```mermaid
flowchart TD
    Camera[固定摄像头] --> A[A：视觉识别]
    A -->|棋局观测与识别状态| B[B：博弈算法与对弈主控]
    B -->|目标行列与执行请求| C[C：空间定位与机器人接口]
    A -->|棋盘定位及标定数据| C
    C -->|目标位姿| R[机械控制组：取子与落子]
    R -->|执行状态| C
    C -->|执行结果| B
    R -->|落子后重新拍摄| Camera
```

## 2. 三人任务分配

### A — 机器视觉与棋盘标定

**目标：让系统准确识别棋盘和当前棋局。**

| 工作项 | 实现内容 |
| --- | --- |
| 相机接入 | 图像采集、分辨率配置、相机断开检测 |
| 相机内参标定 | 获取内参、畸变参数并进行畸变校正 |
| 棋盘定位 | 棋盘角点检测、透视矫正、225 个交叉点定位 |
| 棋子识别 | 黑白棋子与空位分类，优先使用灰度/HSV、局部区域统计等传统视觉方法 |
| 棋局观测 | 输出完整 15×15 棋局矩阵，检测手部、机械臂遮挡与画面稳定性 |
| 识别优化 | 光照、反光、阴影、边缘位置、密集棋子等场景测试 |
| 视觉测试 | 保存样本、识别结果和错误案例，提供机器人落子后的棋局观测 |

**代码归属：** `vision/`、`tests/test_vision*.py`、`tests/fixtures/vision/`、`config/vision.yaml`、`docs/vision.md`。

**主要接口：** `observe() -> Observation`；棋盘定位数据通过 `BoardGeometry` 提供给 C。

**交付物：** 可独立运行的识别模块、棋盘标定数据、测试图片及识别报告。A 负责判断图像是否可信；是否接受某次落子由 B 决定。

### B — 博弈算法与对弈主控制系统

**目标：让机器人能够合理下棋，并负责整场对弈的软件流程。**

考虑到五子棋算法可复用成熟开源实现，B 不仅负责算法，还承担原本由 C 承担的主程序、状态机、模块整合、异常恢复等任务。

| 工作项 | 实现内容 |
| --- | --- |
| 博弈算法 | 开源算法调研、许可证检查、适配统一接口；棋型评估、Minimax/Alpha-Beta 或其他合适搜索方案 |
| 对弈规则 | 合法性、胜负、和棋、先后手、棋局重置；第一版建议自由规则，无禁手，三人确认后固定 |
| 算法测试 | 测试必胜点、必防点、空棋盘、满棋盘、非法输入、搜索耗时 |
| 对弈状态机 | 真人回合、视觉确认、机器人决策、机器人执行、落子复检、结束及暂停 |
| 模块整合 | 编写 `main.py`，调用 A 的视觉接口及 C 的机器人接口 |
| 异常处理 | 识别不稳定、非法落子、通信失败、执行失败、复检不一致、暂停与恢复 |
| 操作界面 | 第一版命令行或简易图形界面，显示棋盘、回合、错误状态；难度设置视进度实现 |
| 模拟与整合测试 | 无硬件时通过 Mock 接口运行完整对弈，维护端到端回归测试 |

**代码归属：** `game_ai/`、`controller/`、`ui/`、`main.py`、`tests/test_game*.py`、`tests/test_controller*.py`、`tests/test_integration*.py`、`config/game.yaml`、`docs/game.md`。

**主要接口：** `choose_move(board, player) -> Move | None`，主控调用 `observe()` 和 `place(move)`。

**交付物：** 可单独运行的博弈引擎、对弈主程序、模拟完整对弈演示及异常处理测试。B 负责软件层总集成，但不替 A/C 修改算法或标定实现。

### C — 空间定位与机器人视觉引导（本人）

**目标：让机器人能够将棋盘行列转换为准确的实际落子位置。**

| 工作项 | 实现内容 |
| --- | --- |
| 空间标定 | 建立棋盘坐标系与机械臂基座坐标系的关系；根据固定相机/棋盘条件选择平面映射或外参标定 |
| 坐标转换 | 将棋盘行列转换为机械臂基座下的目标位置与工具姿态 |
| 取放位置标定 | 与控制组确认供棋区、棋盘平面、吸盘 TCP、接触高度及安全高度 |
| SDK 接口 | 适配现场 JAKA SDK，提供连接、状态查询、执行请求与结果返回接口 |
| 精度优化 | 测量棋盘中心、边缘及角点落子偏差，分析系统误差并补偿 |
| 硬件联调 | 与机械控制组确认单位、姿态约定、执行反馈、动作边界与安全条件 |
| 定位测试 | 编写映射测试、模拟机器人接口、实机定位记录及标定说明 |

**代码归属：** `calibration/`、`robot/`、`tests/test_calibration*.py`、`tests/test_robot*.py`、`config/robot.example.yaml`、`docs/robot.md`。

**主要接口：** `grid_to_pose(move) -> RobotPose`、`place(move) -> ExecutionResult`、`get_status()`。

**交付物：** 坐标标定和转换程序、机器人适配接口、模拟接口、落子定位测试报告。

说明：如果棋盘固定且能通过示教建立棋盘平面，第一版可直接计算各交叉点位置，不要求复杂手眼标定。相机、棋盘或基座位置变化时，须检查原标定是否仍有效。

### 2.4 公平性与责任边界

| 成员 | 独立技术任务 | 额外工程责任 |
| --- | --- | --- |
| A | 视觉识别、内参及棋盘图像定位 | 数据采集、遮挡检测、识别准确率测试 |
| B | 博弈算法适配和优化 | 主程序、状态机、软件整合、异常处理、界面与模拟测试 |
| C | 空间标定、坐标转换、机器人接口 | 硬件联调、定位精度及误差补偿 |

三人分别对自己的代码、测试和文档负责。B 牵头软件整合，C 牵头机器人接口联调，A 牵头视觉识别验证；最终实机联调由三人共同参加。不要将所有后期问题交给 C。实际任务量在第一次模块演示后重新评估，若某一模块提前完成，应优先协助公共测试与联调。

## 3. 共享代码仓库与所有权

建议只创建一个 GitHub 仓库（例如 `gomoku-robot`），不要各自建立三个互不关联的项目，最后再复制粘贴。

```text
gomoku-robot/
├── README.md                       # 公共项目说明
├── main.py                         # B：程序入口
├── requirements.txt                # 公共依赖，三人评审
├── .gitignore
├── .github/
│   └── CODEOWNERS                  # 可选，填入实际 GitHub 用户名
├── common/                         # 公共数据结构与接口，三人共同确认
│   ├── __init__.py
│   ├── models.py
│   └── interfaces.py
├── vision/                         # A
│   ├── __init__.py
│   ├── camera.py
│   ├── camera_calibration.py
│   ├── board_detection.py
│   ├── piece_detection.py
│   └── observation.py
├── game_ai/                        # B
│   ├── __init__.py
│   ├── rules.py
│   ├── evaluation.py
│   └── search.py
├── controller/                     # B
│   ├── __init__.py
│   ├── state_machine.py
│   ├── game_controller.py
│   └── exception_handler.py
├── ui/                             # B
├── calibration/                    # C
│   ├── __init__.py
│   ├── board_to_base.py
│   ├── coordinate.py
│   └── error_compensation.py
├── robot/                          # C
│   ├── __init__.py
│   ├── interface.py
│   ├── jaka_client.py
│   └── mock_robot.py
├── config/
│   ├── vision.yaml                 # A
│   ├── game.yaml                   # B
│   └── robot.example.yaml          # C：示例，不含实际连接凭据
├── tests/
│   ├── fixtures/vision/            # A：小型测试样本
│   ├── test_vision.py               # A
│   ├── test_game.py                 # B
│   ├── test_controller.py           # B
│   ├── test_calibration.py          # C
│   ├── test_robot.py                # C
│   └── test_integration.py          # B 维护，三人参与
└── docs/
    ├── team_plan.md                # 公共协作规范
    ├── vision.md                   # A
    ├── game.md                     # B
    └── robot.md                    # C
```

### 3.1 代码所有权规则

- A、B、C 优先修改各自负责的目录。跨模块修改先与模块负责人沟通。
- `common/`、公共配置格式、接口签名及棋盘约定必须三人确认后修改。
- 每个模块须提供独立测试和最小运行示例，不得直接依赖其他成员的私有实现细节。
- B 可以整合模块，但不能随意改动 A/C 的核心实现；发现问题后提交 Issue 或与负责人共同修复。
- 厂商 SDK 若受分发限制，不直接提交安装包；在 `docs/robot.md` 写清版本、安装步骤与支持平台。
- 不提交真实账号、密钥、设备连接凭据、大体积原始视频或个人本地配置。标定参数应记录来源和设备版本，真实设备配置按团队授权共享。

## 4. 统一数据接口（开发前先冻结）

以下是建议的第一版接口契约，供三人共同确认；它们不是已实现的代码。

### 4.1 棋盘与坐标约定

| 项目 | 统一约定 |
| --- | --- |
| 棋盘矩阵 | 15×15，`board[row][col]` |
| 空位 | `0` |
| 黑棋 | `1` |
| 白棋 | `-1` |
| 行列编号 | 0–14，从统一棋盘原点开始 |
| 图像方向 | 标准俯视图左上交叉点为 `(0, 0)`，行向下、列向右；现场设置方向标记防止旋转或镜像 |
| 坐标单位 | 公共机器人接口统一使用 mm；姿态字段、旋转顺序和单位由 C 与控制组确认并记录 |
| 胜负规则 | 由 B 负责，三人统一规则后再测试 |

棋盘编号不等于机械臂的 X/Y 方向。必须以标定结果转换，不能直接将像素坐标或者行列传给机械臂。

### 4.2 公共数据对象

建议在 `common/models.py` 使用 Python `dataclass` 定义，避免各成员分别发明数据格式。

```python
from dataclasses import dataclass
from typing import Optional

Board = list[list[int]]

@dataclass(frozen=True)
class Move:
    row: int
    col: int

@dataclass
class BoardGeometry:
    # 原始图像坐标系中的 15×15 交叉点，每点为 (u, v)，单位 px。
    # A 若使用去畸变图像，应明确该像素域，并与 C 统一。
    grid_pixels: list[list[tuple[float, float]]]
    calibration_id: str

@dataclass
class Observation:
    board: Optional[Board]          # 无可靠观测时为 None
    geometry: Optional[BoardGeometry]
    stable: bool                   # 多帧稳定且无遮挡才为 True
    frame_id: int
    reason: str = ""

@dataclass(frozen=True)
class RobotPose:
    x_mm: float
    y_mm: float
    z_mm: float
    # 姿态用统一四元数表达，顺序 x, y, z, w；C 在 SDK 层转换。
    quaternion_xyzw: tuple[float, float, float, float]

@dataclass
class ExecutionResult:
    ok: bool
    code: str                     # 如 OK, NOT_READY, TIMEOUT, FAILED
    message: str = ""
```

公共接口可使用 `Protocol` 或抽象类约束。建议以下函数由各负责人实现：

```python
# A：获取当前棋局观测
observation = vision.observe()

# B：计算下一步（无可用落子或已终局时返回 None）
move = engine.choose_move(board, player)

# C：将目标行列转换为基座坐标系目标位姿
pose = calibration.grid_to_pose(move)

# C：提供给 B 的执行接口（内部与控制组对接）
result = robot.place(move)
```

`place()` 的语义是一次完整取放请求，返回已确认的执行结果或失败；不能把“命令已发送”当作“棋子已落下”。B 还必须调用 A 的视觉观测做最终棋局复检。真实运行中须有明确的超时和未知状态处理，超时后不自动重发运动指令。

### 4.3 对弈状态机（B 负责）

```text
INIT / 初始化与就绪检查
    ↓
WAIT_HUMAN / 等待真人落子
    ↓
VERIFY_HUMAN / 比较观测与已确认棋局
    ↓
THINK / 博弈算法计算下一步
    ↓
EXECUTE / C 请求机器人取子落子
    ↓
VERIFY_ROBOT / A 重新观测，B 检查实际落子
    ↓
CHECK_END / 判定胜负或继续下一轮
    ├── 未结束 → WAIT_HUMAN
    └── 已结束 → FINISHED

任何阶段异常 → PAUSED / ERROR → 人工确认后恢复
```

- 真人落子应只产生一个合法新增棋子；遮挡或多处变化不能直接接受。
- 机器人目标必须为空位；每次确认后更新逻辑棋局，避免重复落子。
- 执行失败、通信超时或复检不符时进入暂停，确认实际棋盘与机械臂状态后再恢复。
- 相机看到“无人遮挡”不等于安全许可。实体安全互锁、急停、运动区域及人员进入条件由控制组负责，软件不得绕过。

## 5. Git 协作规范

### 5.1 分支策略

| 分支 | 用途 |
| --- | --- |
| `main` | 已通过验收的稳定版本，不直接提交 |
| `develop` | 三人共同联调的集成分支 |
| `feat/vision-*` | A 的视觉开发分支 |
| `feat/game-*` 或 `feat/controller-*` | B 的算法、主控开发分支 |
| `feat/calibration-*` 或 `feat/robot-*` | C 的定位、机器人开发分支 |
| `fix/*` | 缺陷修复分支 |

每项任务从最新 `develop` 新建短期分支；通过 Pull Request 合并到 `develop`，阶段验收通过后再合并到 `main`。建议开启分支保护及至少一名其他成员评审（若仓库权限支持）。禁止未经协商强制推送公共分支。

### 5.2 日常开发流程

第一次加入仓库（将 URL 替换为实际仓库地址）：

```bash
git clone <仓库URL>
cd gomoku-robot
git fetch origin
git switch develop
```

以下以 A 开发棋子识别为例，B/C 更换自己的分支名和目录即可：

```bash
git switch develop
git pull --ff-only origin develop
git switch -c feat/vision-piece-detection

# 完成开发和测试后
git status
git add vision/piece_detection.py tests/test_vision.py
git commit -m "feat(vision): implement piece classification"
git push -u origin feat/vision-piece-detection
```

在 GitHub 创建 Pull Request，目标分支选择 `develop`。如果其他成员已经更新公共分支，先保存自己的工作，再同步最新内容：

```bash
git fetch origin
git merge origin/develop
# 有冲突时与对应模块负责人确认后解决，再执行测试并 push
```

### 5.3 Commit 与 PR 约定

提交格式建议 `type(scope): description`，例如：

```text
feat(vision): detect board intersections
feat(game): integrate alpha-beta engine
feat(controller): add robot verification state
feat(calibration): map board grid to robot base
fix(robot): handle execution timeout
test(integration): cover invalid human move
docs: update module interface contract
```

每次 PR 写清：完成了什么、修改哪些接口、怎样验证、是否有待解决问题。必须附测试结果；接口改动要提前征得三人同意。避免把无关文件、格式化全仓库等操作混入功能 PR。

### 5.4 环境与依赖管理

建议先统一 Python 3.11（最终以厂商 SDK 支持版本为准），使用虚拟环境，并将经验证的依赖版本写入 `requirements.txt`。视觉算法和博弈模块可在 Mac 独立开发；真机联调在确认支持 JAKA SDK 的实验室电脑上进行。

```bash
python3 -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell 可使用 .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
```

公共依赖至少考虑 OpenCV、NumPy、PyYAML、pytest；按需增加 SciPy 等。厂商 SDK 通过独立适配层加载，模拟测试不应要求安装 SDK 或连接机械臂。

建议 `.gitignore` 包含：

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.env
.DS_Store
config/robot.local.yaml
artifacts/
```

## 6. 开发与合并顺序

| 里程碑 | A | B | C | 合并验收 |
| --- | --- | --- | --- | --- |
| M0：项目初始化 | 确认图像输出及棋盘方向 | 建立仓库、公共数据类型及主程序骨架 | 确认坐标、执行接口和模拟机器人 | 三人冻结接口，公共骨架合入 `develop` |
| M1：独立开发 | 静态图片识别、棋局矩阵 | 算法独立对弈、规则单测 | 模拟棋盘坐标映射、Mock 机器人 | 三个模块均可独立运行 |
| M2：无硬件联调 | 提供测试图片和模拟观测 | 串联三个模块与状态机 | 提供可控成功/失败的模拟执行接口 | 完整模拟一局，验证异常分支 |
| M3：真实视觉 | 相机接入、动态棋局、遮挡优化 | 接入真实观测并确认合法落子 | 完成现场标定与坐标验证 | 视觉 + AI + 模拟执行通过 |
| M4：真机联调 | 检测实际落子并复检 | 执行流程、暂停及恢复 | 与控制组低速验证目标点及取放 | 从单次落子到完整对弈 |
| M5：验收 | 识别报告 | 对弈流程和算法报告 | 定位与落子精度报告 | 三人共同演示，稳定版合入 `main` |

说明：里程碑按功能完成度推进，不要求所有人同时完成全部工作。M1、M2 可在无机械臂情况下进行。

## 7. 测试与验收建议

以下为建议验收目标，尚不是实测结果；现场确认棋盘间距、棋子尺寸、相机分辨率及老师要求后再定量化阈值。

| 负责人 | 验收项目 | 建议验收方式 |
| --- | --- | --- |
| A | 棋盘、棋子识别 | 多组空棋盘、稀疏、密集、不同光照、遮挡样本；统计交叉点分类准确率和整盘正确率 |
| A | 真人落子观测 | 手离开后稳定输出；手/机械臂遮挡时不输出可接受的新棋局 |
| B | 博弈算法 | 构造必胜、必防、终局、非法棋局等样例；记录搜索耗时，不返回已占用交点 |
| B | 对弈主控 | 模拟多轮完整对弈及执行失败、通信超时、重复落子、复检失败等情况 |
| C | 空间定位 | 棋盘四角、中心、边缘及随机交叉点测量，记录平均与最大落点误差（mm） |
| C | 机器人接口 | 模拟成功、故障、超时；实机按控制组安全规范验证目标点和执行反馈 |
| 三人 | 完整系统 | 实际人机交替下棋，确认识别、决策、执行、复检和异常暂停闭环 |

真机测试须有老师或控制组授权、工作区隔离、低速验证与可用急停；真人落子时机械臂不得同时进入棋盘操作区。不能仅靠软件状态机或视觉识别保证人身安全。

## 8. 第一阶段任务清单

### 公共任务

- [ ] 创建共享 GitHub 仓库并邀请三名成员。
- [ ] 建立 `main`、`develop` 和目录骨架。
- [ ] 确认棋盘尺寸、原点方向、黑白棋编码及规则。
- [ ] 确认公共数据结构和函数接口，提交至 `common/`。
- [ ] 确认 Python 版本、依赖、相机型号和实验室机械臂 SDK 环境。

### A

- [ ] 获取固定相机画面或准备棋盘测试图片。
- [ ] 实现棋盘定位和棋子识别最小版本。
- [ ] 输出统一 `Observation`，提供至少一组测试样例。

### B

- [ ] 调研并选择博弈算法，确认开源许可证。
- [ ] 实现统一 `choose_move()`，完成规则和算法测试。
- [ ] 编写主程序、状态机与模拟对弈入口。

### C

- [ ] 确认控制组提供的动作接口及状态反馈方式。
- [ ] 实现行列到目标位姿的模拟映射及单元测试。
- [ ] 实现 `mock_robot.py`，提供成功和失败的模拟结果。
- [ ] 确认现场棋盘、相机、机械臂基座及吸盘 TCP 标定条件。

## 9. 待确认事项

1. 实际相机型号、分辨率、安装高度和镜头视野。
2. 棋盘实际交叉点数量、间距、安装方向及是否会移动。
3. JAKA 控制器版本、SDK 支持平台、机械控制组可提供的接口。
4. 吸盘 TCP、供棋区、棋盘高度、允许落子偏差与安全操作流程。
5. GitHub 仓库地址、三人账号、规则细节及最终验收指标。

> 最终原则：A 对识别质量负责，B 对博弈和软件流程负责，C 对定位和机器人接口负责。接口先统一、代码分模块、开发可并行、合并有测试、故障有归属，最终由三人共同完成系统验收。
