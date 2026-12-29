# Phase 3 双视角部件记忆

## 运行

本机常驻服务通过权限为 0700 的用户私有目录提供 Unix socket。视觉和仿真容器均禁用网络。默认 GPU 4 加载视觉模型，GPU 5 跑 Isaac Sim。宿主机的模型、项目代码、RoboDojo、Isaac Sim 和共享资产在容器内只读。运行前需要有 NVIDIA Omniverse 许可授权。

```bash
bash anchor_rua/run_vision.sh 4
bash anchor_rua/run_phase3.sh 5
# 用启动器打印的本次目录名替换 run.XXXXXXXX
bash anchor_rua/run_phase3.sh collect run.XXXXXXXX
```

未通过进程环境变量传递授权时，启动器会在交互式终端等待确认。服务首次启动需等模型加载完、socket 就绪。每个批次有独立的 `artifacts/phase3_live/run.XXXXXXXX/`。启动命令返回表示 Docker 已接收任务。收集命令等待该容器退出、保留退出码和日志、校验每个 seed 再返回。失败时检查 `partial.json` 和各 seed 的 `report.json`。批次中断后可对原容器重新执行 collect。容器退出后仍可收集。首个通过的批次会在项目下创建 memory_store 软链接，保留已有的本地记忆库。latest 指向最后一次收集通过的批次。只有在全部验收通过时收集命令才返回 0。

本机使用已缓存的 DINOv3 ViT-B/16、SAM3 和 Qwen3.5-4B，补齐了 Grounding-DINO Tiny。模型及环境目录由 `run_vision.sh` 的 DINO_PATH、SAM_PATH、LOCAL_VLM_PATH、GROUNDING_PATH 和 VISION_ENV 指定。模型推理在本地进行，无需 API key。视觉服务的 HTTP 接口包括 `/health`、`/segment`、`/dino_features`、`/dino_match`、`/dino_match_epipolar` 及本地 VLM 的 `/som`。RGB 和二值掩码采用 PNG，特征按形状及 FP16 字节传输。Docker 挂载私有套接字，独立部署时可用模块默认的 127.0.0.1:8765。

## 部件绑定

- 单进程创建一次环境，依次 reset 布局 0 到 5。头部相机识别瓶子和接收杯，检测框决定观察腕的朝向。重新采集两路 RGB 并分割，各视图只保留目标的主体连通域。
- 冷启动使用空的批次目录。主相机给出骨架或轮廓候选点，每个部件一次离散选择。实测默认本地 Qwen。可注入的 mock 仅用于测试，使用 mock 的批次不计正式通过。若应用自行使用 OpenAI-compatible 客户端，需提供 VLM_BASE_URL、VLM_MODEL 和 VLM_API_KEY。只有主视角标记图和简短选择题进入 VLM。
- 记忆以几何类别和物体部件分层索引。任务成功后仅 seed 0 提交 JSON 索引与双视角 .npy 特征。后五次重新打开同一个 memory_store，禁止调用 VLM。每个锚点用 DINO 余弦峰值及高分集合的均方根离散度判定 A、B、C 路由。每个部件独立选择几何可行区，轮廓根据方向、障碍距离及可达性评分。
- 桌面是已标定的 0.746 m 工作平面，搜索其上 0 到 0.4 m。副视角仅在掩码与极线段交集计算 DINO 匹配。对重复纹理，另用可见开口或由开口估计的支撑平面消除歧义。每个匹配记录原始峰值、所选点得分、样本数、支撑偏差、视差角和三角化误差。独立开口重投影误差在施加极线约束前计算。
- 倒水实例假设初始容器直立，接收杯内壁浅色，瓶口内圈为金色。RGB 外观规则只用于提取可见圆口、限制候选区域和悬停视觉伺服。瓶颈取多截面弦长以排除瓶肩，接收杯开口宽度排除把手。L 用三角化点间距，W 用弦长和三角化所得光轴距离，H 相对桌面。开爪前拒绝超过 88 mm 的抓取。低位间隙与回撤按原型中的直径倍数计算，并限制在已验证的动作范围。
- 与 Phase 2 共享 `tests/pour_execution.py` 中的 TCP 四原语执行过程。Phase 3 不加载旧手工标注或整体平移。验收器只在动作结束后返回原生标量结果，写入记忆的唯一任务判据是 task_success。控制回路不使用粒子计数、深度图或物体真值。

## 核查与复现

```bash
python -B -m unittest discover -t . -s anchor_rua/tests -v
python -B -m anchor_rua.tests.vision_probe --socket /tmp/anchor-rua-vision-$(id -u)/vision.sock --out anchor_rua/artifacts/phase3_live/textureless
```

离线合成圆盘只验证平坦响应下的 PCA 回退和被遮挡轮廓的动态选择，不计入六个实测布局。每个批次的 summary.md 链接到双视角图、悬停与倾倒关键帧和逐步报告。Phase 2 最后一次执行对应的 Kit 日志在 11:59:15 UTC 完成阶段关闭，Docker 事件记录同一时间窗内的容器 b29f891d2c4c 于 11:59:17 正常退出 0。外层返回 143 表示 SIGTERM，历史记录未保留信号发送者。分离启动、收集退出码和检查批量报告可以独立辨别这三类结果。

## 并行复测及录像

默认用 `python3 -B anchor_rua/run_phase3_parallel.py --check` 检查独占资源。运行须已授权 NVIDIA Omniverse 许可，并将 OMNI_KIT_ACCEPT_EULA 和 ACCEPT_EULA 通过当前进程环境传给 Docker。下列共享模式仅适用于已获授权的服务器。

```bash
python3 -B anchor_rua/run_phase3_parallel.py --allow-shared
```

共享模式按剩余显存选择 6 张不同的设备，在启动前核实每张新设备至少有 20 GiB 余量。该设置来自本机实测所需的视觉和 Isaac 显存，不能预留其他作业可能随后分配的显存。程序重启本项目的视觉容器，保持模型串行推理，进程显存上限为设备容量的 30%。HTTP 超时默认 180 秒，连接失败最多追加两次请求。SoM 调用不自动重发。

1. 在新批次目录创建空库。Seed 0 使用本地 Qwen3.5-4B，原生成功后才允许写库。程序确认原生通过、诊断通过、原型落盘和视频编码通过。
2. 重新检查 5 张仿真卡。每个容器只挂载一张 GPU，按设备 UUID 设置 CUDA_VISIBLE_DEVICES。每隔 4 秒发起一次启动请求。每个仿真都有独立的临时目录、Kit 缓存、日志和 seed 输出子目录。热启动库挂载为只读，入口还检查操作系统的只读标志。
3. 运行期间每次动作后采集一帧头部 RGB，另有初始帧。主控等待所有容器退出，分别检查退出码与原生指标，调用 FFmpeg 编码 H.264 MP4、使用 ffprobe 核对帧数，最后生成 batch.json 和 summary.md。单 seed 耗时按 Docker 启动和退出时间计算，包含仿真初始化，视频编码单列。并行阶段耗时包括错峰等待。
4. 视觉筛选会保留 Top-K 候选，按文本置信度、裁切、与已知掩码的 IoU 和包含率、0 到 0.35 m 质心对极带交集筛选。精匹配仍在 0 到 0.4 m 截断极线内进行。开口边界锚点只在边缘带匹配，中心锚点限于开口区域。颜色相似、峰背比低或高分区分散时可用 PCA 规范坐标回退。用水平圆口假设在校正平面拟合上轮廓。若初始结果低于独立顶缘推算或双路轮廓高度超过 10 mm，重新定位并检查。几何门限未通过时最多再观察一次。

离线对照可用 `python -B -m anchor_rua.tests.phase3_diagnostics anchor_rua/artifacts/phase3_live/run.sE9c3QSf anchor_rua/artifacts/phase3_live/cpu_geometry` 复现。它只处理已经保存的 RGB、标定、掩码和动作日志。

如外层等待进程被 SIGTERM 中断，不要重新启动仿真。用 `python3 -B anchor_rua/run_phase3_parallel.py --collect parallel.XXXXXXXX --vision-index 0` 重新连接同一批次并核对 Docker 退出码。目录名和视觉卡编号需对应实际运行。
