# 视觉模块文档(A 负责)

> 负责人:A(机器视觉与棋盘标定)。本文档随 `vision/` 代码更新。

## 1. 模块概览

```
vision/
├── __init__.py            # 对外导出
├── config.py              # 配置加载与默认参数
├── camera.py              # 相机接入(OpenCV VideoCapture 封装 + 离线图像源)
├── camera_calibration.py  # 张正友棋盘格标定、内参存取、去畸变
├── board_detection.py     # 棋盘四角检测、透视矫正、225 交叉点定位
├── piece_detection.py     # 交点邻域 黑/白/空 三分类
├── observation.py         # observe() 主接口:串起全流程 + 遮挡/稳定性
└── __main__.py            # 独立运行入口(python -m vision)
```

**主接口(对 B):**

```python
from vision import VisionSystem, load_vision_config

system = VisionSystem(load_vision_config("config/vision.yaml"))
obs = system.observe()          # -> Observation(board, geometry, stable, frame_id, reason)
```

- `board`:15×15 棋局矩阵,**空 0 / 黑 1 / 白 -1**(按分工规范 §4.1)。
- `geometry`:225 个交叉点在图像中的像素坐标(`BoardGeometry`),供 C 做坐标转换。
- `stable`:无遮挡、相机模式下连续 N 帧棋盘一致才为 True;单张图片模式定位成功即为 True。
- A 只负责判断图像是否可信;是否接受某次落子由 B 决定。

## 2. 识别流程

1. **取图**(相机或离线图片)→ 有内参时自动去畸变;
2. **棋盘定位**:灰度 + Otsu 阈值 → 取"凸包面积最大"的暗色连通域(棋盘边框+网格线整体远大于单颗棋子;凸包消除压在边框上的白棋造成的凹口)→ 凸包多边形逼近初定四角 → **沿四条边框取暗色像素带拟合直线,取线交点得四角**(对边框上的棋子/图像边缘裁剪鲁棒,两轮由宽到窄迭代);
3. **透视矫正**:把棋盘矫正到 canonical(15×15 规则网格,单格 30px),225 个交叉点经单应矩阵映射回原始图像坐标;
4. **棋子分类**:先估计棋盘木色背景(每格中心采样取中位数),再对每个交点取中心圆盘:
   - **饱和度判据**——木色棋盘 S≈135,黑白棋子 S≈0;星位小黑点(半径 2.5mm)不会把邻域饱和度拉到棋子水平;
   - 判有棋后用 **V(亮度)分黑白**:V<120 黑,V≥120 白;
   - ⚠️ 本棋盘木色很亮(V≈244),与白棋(V≈255)几乎同亮,只靠亮度会漏判白棋,饱和度是关键判据;
5. **遮挡与稳定性**:棋盘区内肤色占比(先形态学开运算滤掉网格线边缘的抗锯齿细条)、相机模式帧间差分与连续一致帧计数。

## 3. 运行与测试

```bash
# 依赖
python -m pip install -r requirements.txt

# 独立运行(A 的交付物之一)
python -m vision tests/fixtures/vision/midgame_board.png --config config/vision.yaml
python -m vision <图片> --save out.png     # 保存标注了交点与分类结果的图
python -m vision --camera --config config/vision.yaml   # 实时相机模式

# 全部测试(54 项)
python -m pytest tests/ -v

# 重新生成测试样本(改棋盘设计图或棋子直径后)
python -m pip install -r requirements-dev.txt
python tests/fixtures/vision/generate_fixtures.py --dpi 100
```

测试样本由团队棋盘设计图(`tests/fixtures/vision/board_design.pdf`,31.4×32.6cm,
格距 20.0×21.0mm)渲染,含空盘、中局(四角/星位/中心密集 2×2/孤子)和
透视变形三种场景,棋盘矩阵与 225 交点坐标带 ground truth。
当前测试结果:角点与交点定位误差 < 1px(透视变形下 < 0.9px),
三组样本棋局矩阵识别零错误。

## 4. 相机内参标定(现场流程)

```python
from vision import Camera, collect_chessboard_frames, calibrate, save_intrinsics

cam = Camera(index=0, width=1280, height=720)
if not cam.open():
    raise RuntimeError("摄像头打开失败:检查连接、占用与 camera.index")
try:
    frames = collect_chessboard_frames(cam, pattern_size=(9, 6), square_mm=20.0,
                                       max_frames=25)
    intrinsics = calibrate(frames, pattern_size=(9, 6), square_mm=20.0,
                           source="相机型号+标定日期")
    save_intrinsics("config/camera_intrinsics.yaml", intrinsics)
finally:
    cam.release()
```

- 棋盘格单元尺寸按实际打印的标定板填写;
- **采集时多角度倾斜**(±15°~40°)、覆盖画面中心和边缘。只拍正对视角会导致
  fx/fy 与畸变系数互相换位(退化配置,拟合残差小但内参错——合成数据上已
  实测:全部正对时 fx/fy 各偏约 5%);
- 纯平面内旋转(绕光轴转棋盘)不提供透视信息,不计入倾斜样本;
  另外经典 findChessboardCorners 对平面内旋转 >~17° 会漏检,采集时
  以真实倾斜为主;棋盘不需要贴到图像边缘(实测边缘处畸变+裁剪反而
  降低检测质量,边距 ~10px 即可);
- `collect_chessboard_frames` 已内置姿态多样性筛选:相似位姿的连拍帧
  会被跳过(旋转姿态角差 + 平移方向/距离);倾斜帧不足或倾斜方向单一
  (只绕一个轴)会发出警告。默认倾斜阈值 **0.26 rad(≈15°)**;
- **真实相机是持续视频流,采集不会自己结束**:`collect_chessboard_frames`
  在采满、读取达到 `max_attempts`(默认 1000 帧)、超过 `timeout_seconds`
  (若设置)、`should_stop` 回调返回 True、read 失败或 Ctrl+C 时退出,
  提前退出时已采帧原样返回;
- `calibrate()` 的默认行为:fix_k3=True(普通网络相机场景 k3 与 k2 强相关,
  放开 k3 会污染 k2/k1,畸变很大的镜头可关闭)、自动剔除角点误检的离群帧
  (逐帧重投影误差超过 max(0.5px, 4×中位数),原始帧编号在警告中列出并
  记入 `rejected_indices`)、分辨率不一致直接报错、**strict_diversity=True
  标定质量门槛**。⚠️ **拟合残差小 ≠ 内参正确**:全正对或同一旋转的
  退化帧集实测 rms 可小到 0.05px 而 fx 偏差超过 70%。strict 模式下用
  标定外参检查:
  - **旋转多样性**(与位置多样性分开统计):互异旋转姿态 ≥4 个,
    角度差 ≥11.5°——平移不能代替旋转;
  - **倾斜帧数** ≥3(倾斜角 ≥15°);
  - **倾斜方向**:真实方向去重,要求 ≥2 个方向差 ≥57° 的有效方向
    (单一斜向倾斜同时有 nx/ny 分量,按分量覆盖会被骗过);
  - **重投影误差**:rms 超过 `max_rms`(默认 1.0px)即拒绝;
  - **内参合理性**:焦距/主点/畸变系数的数量级检查(拦明显异常值)。
  不满足直接抛 ValueError 拒绝生成正式内参;确认数据可用时才传
  `strict_diversity=False` 强制继续(会警告)。**不要用调低门槛来绕过
  采集问题**。
  **高阶畸变项(k2/k3)本身弱可观测,解读时要谨慎**;fix_k3=True 只是
  减少参数耦合,不代表真实镜头 k3 恒为 0——畸变明显的镜头应传
  fix_k3=False 并人工检查各系数的合理性(30 组随机合成数据实测 k2
  误差可达 0.18,真实相机只会更差);
- **标定分辨率与实际使用分辨率保持一致**。`Undistorter` 在尺寸不一致时
  会按比例缩放内参并告警,但这是近似处理,现场应固定分辨率或重新标定;
- 内参文件默认被 `.gitignore` 排除(设备相关数据);如需共享,在 `source`
  字段写明相机型号与标定日期;
- 标定后 `VisionSystem` 自动去畸变,`BoardGeometry.calibration_id` 变为
  `undistorted:<id>`——**C 拿到交叉点坐标时须按该字段确认像素域**。

## 5. 已知局限与待现场调参

| 项 | 现状 | 现场改进方向 |
| --- | --- | --- |
| 棋盘检测前提 | 棋盘必须是画面中面积最大的暗色四边形 | 背景复杂时加 ROI/换检测方式;`board.threshold` 可改固定阈值 |
| 棋子分类阈值 | 基于设计图渲染样本标定 | 用真实相机照片重新调 `piece.*`;白棋反光、黑棋高光需处理 |
| 手部遮挡 | 肤色+运动检测;木色与肤色极像,暗光下可能误报 | 相机模式有帧间运动检测兜底;可加"手离开后 N 帧稳定"策略 |
| 方向约定 | 左上交叉点 (0,0),行向下、列向右 | **现场在棋盘上做方向标记**,并在首次联调确认无旋转/镜像 |
| 棋子直径 | 样本按 21.5mm 生成 | 现场实测棋子/棋盘尺寸,更新样本或阈值 |

## 6. 待三人确认的冲突(重要)

1. **相机安装方式**:分工规范(以它为准)写 Eye-to-Hand 独立支架固定相机;
   综合方案 PPTX 第 6 页写 Eye-in-Hand 相机装机械臂末端。两者影响
   内参标定流程和 C 的坐标转换方案,联调前必须与机械组/电控组确认现场
   实际安装。
2. **棋盘编码**:分工规范 §4.1 用 空0/黑1/白-1;综合方案 PPTX 第 7、10 页
   用 0/1/2。`common/models.py` 与 `piece_detection.py` 按分工规范实现,
   如改编码,只需改 `common/models.py` 的常量定义和此处说明。
3. 棋盘格距(20.0×21.0mm,非正方形)、供棋区、落子偏差等现场实测后定。

## 7. 里程碑对照(分工规范 §6)

- **M1 静态图片识别** ✅ 完成:棋盘定位+棋子识别+统一 Observation,测试样本齐备。
- **M2 无硬件联调**:配合 B 的状态机,提供测试图片与模拟观测(已可直接用
  `observe_image()` / `ImageSource` 离线回放)。
- **M3 真实视觉**:现场相机接入、内参标定、动态棋局、遮挡优化、阈值调参。
- **M4/M5**:落子复检、识别报告(建议统计交叉点分类准确率与整盘正确率)。
