# AnchorRUA · Phase 1 和 Phase 2

在包含 `anchor_rua/` 的目录运行以下命令。默认任务为 `pour_liquid_into_cup`，使用双臂 ARX X5、一个环境、评测种子目录 0、布局索引 0。Phase 1 只做标定检查。[Phase 2](#phase-2--固定布局的双视图倾倒) 执行抓取和倾倒。

## Phase 1 · 无头仿真验收

本机已有的 Isaac Sim 5.1 和 RoboDojo 可用以下脚本启动。将 5 替换为可用的物理 GPU 编号。脚本依赖本机 Docker 权限、NVIDIA 容器运行时和已缓存的 CUDA 镜像。它把单张卡映射为容器内的 0 号卡，只读挂载依赖和源码，禁用网络。Kit 沿用操作者已有的许可设置，可能在交互终端提示确认。

```bash
bash anchor_rua/run_phase1.sh 5
```

如果已在配置好的 RoboDojo 环境内，可以直接运行 Python 入口。使用 `ROBODOJO_ROOT` 指定包含 `env/`、`XPolicyLab/`、`third_party/` 和 `Assets/` 的目录。

```bash
python -m anchor_rua.tests.test_01_reprojection --task pour_liquid_into_cup --seed-dir 0 --seed 0
```

查看 `anchor_rua/artifacts/phase1_live/report.json` 和三张同名相机 PNG。只有本次报告的 `source.mode` 为 `live` 且 `phase1_accepted` 为 `true` 才通过第一阶段。Docker 脚本在独立的 `run.*` 目录下检查本次报告及三张图片，成功后才更新上级目录。若中途失败，请查看终端打印的本次目录。

## CPU 回放和单元测试

Python 3.10+ 需要 NumPy、SciPy 和 OpenCV。本机可使用以下命令。

```bash
PY=/mnt/hwdata/cfy/miniconda3/envs/fastwam_robotwin/bin/python
export ANCHOR_RUA_REPLAY=../Fast-RUA/work/robodojo_align_cache.npz
"$PY" -m unittest discover -t . -s anchor_rua/tests -v
"$PY" -m anchor_rua.tests.test_01_reprojection --replay "$ANCHOR_RUA_REPLAY"
```

回放按键读取三路 RGB、内外参和双臂末端位姿。输出目录为 `anchor_rua/artifacts/phase1_replay/`。不设置 `ANCHOR_RUA_REPLAY` 时，单元测试会跳过三个依赖录像的用例。

## 测量方法

- `RoboDojoAdapter.calibration_snapshot()` 一次读取三路图像和双臂法兰位姿。相机外参右乘 `diag(1,-1,-1,1)`，将 USD 相机坐标转换为 OpenCV 光学坐标。输入位姿顺序为 `xyz + qw,qx,qy,qz`，单位为米。
- 红十字标出投影位置，青色圆环标出 RGB 实测点。报告记录双臂末端原点在各视图的像素坐标、带符号的相机 Z 和可见性。复位时腕相机位于法兰前方，法兰原点在相机后方，图上仅标明原因。
- 每只手使用两个完全张开时的指尖内侧上角。偏移来自 X5A 的 joint7/8 安装位置、44 mm 单指行程和指尖模型尺寸。检测器仅用 RGB，在 640×480 初始姿态的固定区域内查找暗色手指轮廓。改变相机分辨率、初始关节或夹爪开度需要重新选择测量点。
- 每个角点在头部和同侧腕部各测量一次。用两幅图的实测像素进行 DLT 三角化和高斯牛顿优化，再减去由末端朝向旋转后的已知偏移，独立恢复末端位置。8 次重投影误差均需小于 3 px，4 次位置误差均需小于 5 mm。任何标记缺失都会失败。
- 适配器保留原生双臂动作格式。Phase 1 关闭运动规划器，仅验证观测和几何。原生 `take_action` 未提供力反馈和柔顺控制，适配器将接触力返回为 `None`，并显式拒绝柔顺模式。

## Phase 2 · 固定布局的双视图倾倒

工作区设计文档为 `anchorrua-engineering-spec-final.md`。使用 `pour_liquid_into_cup`、评测目录 0、布局索引 0。场景中的源容器是酒瓶，接收容器是红色马克杯。脚本将源容器映射为 `cup`，接收容器映射为 `bowl`，对应 `cup::neck`、`cup::rim`、`bowl::center` 三个局部坐标系。

在仓库根目录运行。脚本沿用 Phase 1 的只读挂载和独立缓存。仅需检查标注时可在命令后添加 `--capture-only`，它会在采集双视图后停止。

```bash
bash anchor_rua/run_phase2.sh 5
```

- **标注与几何**　右腕根据头相机粗略像素 (275, 230) 和桌面高度先验选择观察位，刷新 RGB。两幅图均为 640×480。人工像素对、宽度弦和瓶底参考点见 [pour_pixels.py](tests/pour_pixels.py)。三角化瓶底中心估计桌面高度。瓶颈向瓶口的轴近似竖直，因此用水平进给方向消解偏航歧义。宽度取头相机中的人工截线和三角化得到的光轴距离。高度取顶部锚点与桌面之差。更换种子、相机、观察姿态或物体后需重新标注。
- **TCP 与指尖**　`get_ee_pose`、`move_ee_pose`、`snapshot` 和刚体链统一使用 TCP。X5 的 TCP 在 link6 的 +X 方向 145 mm 处。偏置来自机器人标定，与 Phase 1 的指尖角点不同。实测手指行程用于更新角点投影。仅 Phase 1 的 `calibration_snapshot` 保留法兰坐标。Phase 2 使用 X5A URDF 几何和连续关节初值做本地逆解，经 RoboDojo 原生双臂关节动作执行，无需写入共享规划器配置。
- **操作**　左手到达瓶口上方后下降到瓶颈。闭合时用实测 TCP 锁定 `T_rim_from_tcp`。抬高瓶底越过接收杯口后，将源瓶的倾倒侧口沿对准接收杯中心。抓取后抬高右腕视角。以倾倒开始时的口沿为固定旋转中心，每步绕局部 v 轴转动 1.5°，目标角度 −120°。反向旋转使瓶身回正。
- **诊断**　`artifacts/phase2_live/run.*/` 保留各次试验。通过的试验还将结果发布到 `artifacts/phase2_live/`。黄色和青色分别表示 p1 和 p2，红绿蓝为 u、v、w 轴，红十字为指尖，绿色圆圈为视觉观测。原始头相机图和右腕图分别以 `_rgb.png` 和 `_wrist_rgb.png` 结尾。报告中 `rim_from_tcp_m` 来自实际 TCP 与闭合时的刚体链，依赖无滑移假设。它不能独立测量物体在夹爪内的滑移。结合 RGB 重投影和原图检查。原生任务成功信号仅在末尾记录。


### 读验收结果

从 [summary.md](artifacts/phase2_live/summary.md) 查看当次运行的关键帧和指标。控制回路只使用 RGB、相机标定与机器人本体反馈。末尾在 `report.json` 中单独记录 `task_success` 和干跑的 `dry_run_checks`。干跑通过只说明完成了抓取、悬停和定点旋转。液体是否成功转移须另看任务信号及回正后的原图。

本例设置的验收阈值如下。几何检查要求三角化平均重投影误差不超过 6 px，视线夹角离 0° 和 180° 至少 10°。悬停要求口沿原点与目标的水平偏差小于 12 mm，瓶口中心的头相机重投影误差小于 6 px。倾倒要求刚体链推算的口沿最大位移小于 5 mm，TCP 实测和理论弧长相差小于 5 mm，实际转角误差小于 2°，最小夹爪开度大于 5 mm。

- [trajectory.csv](artifacts/phase2_live/trajectory.csv) 每行包含一个转角采样点的目标和实测 TCP、目标口沿和推算口沿、半径、位移及夹爪开度。三维位置用米，派生长度用毫米。
- [fingertips.json](artifacts/phase2_live/fingertips.json) 记录每张关键帧的指尖角点投影。左臂仍在初始位时，用 Phase 1 的头相机轮廓检测器独立测量两个角点。其他姿态只绘制预测位置。落在图像范围内的点也可能被遮挡。
- `frame` 接受两点或三点人工标注。当前未提供动态选点和障碍分割，非空的 `avoid_parts` 或 `avoid_objs` 请求会被显式拒绝。本例通过先提升再平移保证瓶底有净空。可选的 `ReprojectionGuard` 在每个运动路点前读取外部测量回调及非阻塞命令队列。本次干跑的视觉伺服发生在两次 `align`，倾倒过程仅记录轨迹和关键帧。
