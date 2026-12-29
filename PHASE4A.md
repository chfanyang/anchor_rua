# Step 4A 倒水脚本的演化与部署

当前任务限定为 `pour_liquid_into_cup`。基线、相机标定和部件记忆来自 `artifacts/phase3_live/parallel.or71s67s/`。脚本入口在 `tasks/pour_liquid_into_cup.py`，`tasks/pour_motion.py` 负责绑定当前布局、按局部尺度换算动作和记录执行进度。部署时要使用 `artifacts/phase4a_live/frozen.json` 中的脚本和参数。单独实例化 `Settings()` 得到 Phase 3 起点。

## 本机运行与收集

项目根目录为 `anchor_rua/` 的上一级。需要已有的 Phase 3 归档、可用的 Docker、NVIDIA GPU、ffmpeg 和 ffprobe。运行 Isaac Sim 前需已接受对应的 NVIDIA 许可，在当前进程中传入 `OMNI_KIT_ACCEPT_EULA` 和 `ACCEPT_EULA`。本机视觉服务已在 GPU 0 上常驻，支持带锁的 `/semantic`。只有服务尚未启动时才需要执行 `bash anchor_rua/run_vision.sh 0`。

```bash
export OPENBLAS_NUM_THREADS=1
export ANCHOR_RUA_REPLAY=../Fast-RUA/work/robodojo_align_cache.npz
mkdir -p anchor_rua/artifacts/phase4a_live
python -B -m unittest discover -s anchor_rua/tests -t . -v >anchor_rua/artifacts/phase4a_live/cpu.log 2>&1
python -B -m anchor_rua.agent.offline_evolve --rounds 5
python -B -m anchor_rua.tests.phase4a_batch
python -B -m anchor_rua.tests.phase4a_report
```

- 本机采用授权共享模式。每个批次通过 nvidia-smi 选择除 GPU 0 以外至少剩余 20 GiB 的不同设备，按占用从低到高分配。错峰启动间隔 4 秒。每个 worker 使用独立的 Kit 缓存、输出挂载和单卡 UUID。
- 上述命令处理同一个批次。中断后重复对应命令会读取已有的归因、候选和启动记录，重新连接已启动的容器。已收集的门控批次沿用其原始记录。汇总时需保留 Docker 容器元数据，以便核对只读挂载。全新实验应先单独归档现有批次。
- 报告和可机读验收结果分别为 `artifacts/phase4a_live/summary.md` 和 `acceptance.json`。每个布局的 `report.json` 包含原生 rising edge、结束计数、时序观测、事件和热修补丁。录像从初始帧开始，每次动作一帧。

## 候选与冻结

离线归因使用真实本地 Qwen3.5-4B 对 RGB 诊断叠加图和故障摘要作受限选择，结果只允许包含类别与对应的局部补丁。每轮独立保存诊断、原始响应、候选和五卡结果。候选校验会拒绝越界、跨类别和姿态字段。脚本按白名单语法解析并分派原语，不能执行生成的 Python 代码。

- 五个不同的布局和设备必须都有原生结果、进程退出码 0、部署模型调用 0。仅当成功数提升，或持平且成功样本平均节省至少 10 步、最少剩余步数不下降，才更新 `qualified.json`。预算最多五轮，达到五个成功便停止。
- `frozen.json` 保存通过门控的脚本与任务标量。视觉记忆在整个 Step 4A 中只读。部署前核验获选批次的源码及记忆摘要，部署后再核验一次。Seed 0 单独复核，不参加候选选择。

## 中断行为与适用范围

每个关键路点查询非阻塞队列并在新 RGB 帧上检查目标。当前头部相机固定，哨兵以分割区域模板在预测位置附近搜索，置信度不足时跳过该帧。超过 20 px 时暂停，使用头部与右腕的 RGB 重新定位接收杯。重新三角化与观测相差超过 12 px 时中止。该路径保留持瓶变换，无语言模型调用。目标长时间遮挡或移出局部搜索窗时无法保证检测。

实时指令通过 `PourMotion(..., commands=queue)` 传入，调用方可使用 `queue.put(text)`。仅在用户事件触发时请求一次本地模型。修补仅在本次执行中生效。切换抓取点要求已观测对应部件且尚未抓紧，宽度超限时拒绝。避障补丁要求障碍物已定位，检查 TCP 路径与保守包围柱，受阻时停止。该检查不包含整臂碰撞规划。归位接口按原生 reset 后的编码器读数做限速五次插值，保持手爪命令，调用方需确保路径已清空。

物理移位和文本注入仅在 `tests/test_04a_evolve_and_runtime.py` 中发生。接收杯平移量来自测试外壳，不进入控制。原生液体计数只用于离线归因和验收。

## 本次归档的特殊情况

本次初版运行期提示把脚本放进输入 JSON，模型复述脚本导致响应截断。首批部署仍完整保存在 `deployment/`。现在的 `agent/runtime_patcher.py` 仅将输入脚本与可写参数分开，并将输出要求置于指令之后。完整差异在 `revision/prompt.diff`，该修订在初版五卡门控后发生。脚本、任务参数、视觉记忆和所有其他策略文件摘要维持不变。

已完成的归档无需重新执行门控或首批部署。针对该版本的插话事件独立复测使用 `python -B -m anchor_rua.tests.phase4a_batch --override-only`，它要求与原部署相比仅运行期补丁模块有变化。仅核对归档可执行 `python -B -m anchor_rua.tests.phase4a_report`。若在新目录从当前源码全新运行，应重新生成各轮验证结果，以本次实测日志为依据的历史说明仅适用于当前归档。
