# 五子棋机器人

使用固定相机和 JAKA Zu 7 的人机五子棋项目。当前支持视觉样图识别、无硬件对弈和模拟落子。

## 本地运行

首次配置时，在项目根目录用 Python 3.11 创建虚拟环境。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

环境就绪后，激活 `.venv` 并运行演示或测试。

```sh
source .venv/bin/activate
python -m pytest -q
python -m ui.graphical                 # 鼠标点棋盘，和 B 的博弈引擎对弈
python main.py                        # 对弈主程序（真人 vs 机器人，Mock 硬件）
python main.py demo 7 7               # C 模块：单点标定与模拟取放演示
python main.py demo 2 5 --outcome timeout
```

图形试玩需要 Python 自带的 Tkinter 和桌面环境。打开后执黑先手，可点击交叉点或用方向键和回车落子。

中心点演示（`python main.py demo 7 7`）应输出 `(440.00, 247.00, 50.00) mm`。可用 `--outcome failed` 或 `--outcome timeout` 模拟失败，程序返回退出码 1。超时后模拟机器人进入 `UNKNOWN`，拒绝后续取放请求。

## 模块分工

| 目录 | 负责人和接口 |
| --- | --- |
| `vision/` | A 实现 `observe() -> Observation` |
| `game_ai/`、`controller/`、`ui/` | B 实现 `choose_move()`，负责对弈状态机与视觉复检 |
| `calibration/`、`robot/` | C 实现 `grid_to_pose()` 和 `place()`，对接控制组 |
| `common/` | 共用接口及数据结构，按团队文档起草 |

详见 [三人任务分工与代码协作规范](docs/team_plan.md)。

## 棋盘与标定

- 棋盘使用 `board[row][col]`，行列均为 0–14。以标准俯视图左上交点为原点，行向下、列向右。
- PDF 图稿外尺寸 314 × 326 mm，网格跨度横向 280 mm、纵向 294 mm，分别等分 14 格。棋盘编码为空位 0、黑棋 1、白棋 -1。
- `config/robot.example.yaml` 记录左上、右上、左下三个模拟基座点和模拟吸盘姿态。坐标转换使用这三个点，支持不同轴间距和棋盘的实际安装方向。
- 真机联调需现场测量三个棋盘点、确认吸盘 TCP 和姿态，并对接控制组的取放接口。当前入口始终使用模拟机器人。
