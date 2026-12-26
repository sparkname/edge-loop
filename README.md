# EdgeLoop：边缘约束下的轻量多模态感知与指令闭环

面向考研复试的工程化项目。在 **RTX 3050 Laptop 4GB** 笔记本上模拟边缘算力，完成检测追踪、后端对照、规则优先的指令解析，以及可视化状态机闭环。

本项目**没有**实体机器人和 ROS2。闭环发生在可视化状态机里，不是底盘控制。数值全部来自 `experiments/*.csv` 与 [`experiments/UPGRADE_REPORT.md`](experiments/UPGRADE_REPORT.md) 的本机实测。

```mermaid
flowchart LR
  inputSrc["输入源 视频或摄像头"] --> inferBackend["推理后端 PyTorch或ONNX Runtime"]
  inferBackend --> byteTrack[ByteTrack追踪]
  byteTrack --> stateMachine[可视化状态机闭环]
  nluParser["NLU规则优先 LLM_API可降级"] --> stateMachine
  stateMachine --> outputSink["输出 窗口 日志 视频"]
```

真实状态名见 [`src/edge_loop/controller.py`](src/edge_loop/controller.py)：`IDLE`、`SEARCH`、`TRACK`、`COUNT`、`NAVIGATE`、`OCCLUDED`。

```mermaid
stateDiagram-v2
  [*] --> IDLE
  IDLE --> SEARCH: 有效指令
  IDLE --> IDLE: unknown或stop
  SEARCH --> TRACK: 检出并锁定
  SEARCH --> SEARCH: 尚未检出
  SEARCH --> COUNT: count意图
  SEARCH --> NAVIGATE: 区域内检出
  TRACK --> TRACK: ID持续匹配
  TRACK --> OCCLUDED: 锁定目标丢失
  OCCLUDED --> TRACK: 同一ID恢复
  OCCLUDED --> SEARCH: 倒计时超时
  NAVIGATE --> NAVIGATE: 区域内仍可见
  NAVIGATE --> SEARCH: 区域目标消失
  COUNT --> COUNT: 持续计数
  TRACK --> IDLE: stop或unknown
  SEARCH --> IDLE: stop或unknown
  OCCLUDED --> IDLE: stop或unknown
  COUNT --> IDLE: stop或unknown
  NAVIGATE --> IDLE: stop或unknown
```

## 环境

- Windows + Python 3.12
- GPU：RTX 3050 Laptop 4GB
- 虚拟环境：`.venv`
- PyTorch：`2.6.0+cu124`
- ONNX Runtime GPU：`1.20.2`（匹配 CUDA 12.x；不要装默认的 1.32，它需要 CUDA 13 的 `cublasLt64_13.dll`）

全局 Python 里的 `torch 2.7.0+cpu` **不要用**。一律走：

```powershell
cd "c:\Users\lin\Desktop\next program"
.\.venv\Scripts\Activate.ps1
```

## 快速演示

```powershell
.\.venv\Scripts\python.exe scripts\run_demo.py
```

窗口快捷键：`1` 找人，`2` 追踪，`3` 计数，`4` 左侧区域，`5` 停止，`q` 退出。

摄像头：

```powershell
.\.venv\Scripts\python.exe src\edge_loop\app.py --source 0 --command "追踪行人"
```

任意本地视频（含手机拍摄 mp4）：

```powershell
.\.venv\Scripts\python.exe src\edge_loop\app.py --source path\to\phone.mp4 --command "追踪行人" --run-id phone_demo
```

## 单元测试

零 GPU、零外网。必须使用项目内解释器：

```powershell
cd "c:\Users\lin\Desktop\next program"
.\.venv\Scripts\python.exe -m pytest -v
```

## 复现实验

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline.py
.\.venv\Scripts\python.exe scripts\export_onnx.py
.\.venv\Scripts\python.exe scripts\bench_backends.py
.\.venv\Scripts\python.exe scripts\bench_backends_deep.py
.\.venv\Scripts\python.exe scripts\eval_nlu.py
.\.venv\Scripts\python.exe scripts\eval_tracking_ablation.py
.\.venv\Scripts\python.exe scripts\eval_robustness_quality.py
.\.venv\Scripts\python.exe scripts\run_closed_loop.py
```

深度补强结论见 [`experiments/UPGRADE_REPORT.md`](experiments/UPGRADE_REPORT.md)。

## 本机实测摘要（与 UPGRADE_REPORT 对齐）

测试视频：`data/videos/people_count.mp4`。  
`vram_peak_mb` 是 PyTorch 张量分配峰值；`gpu_used_mb` 更接近整卡占用。汇报请用后者。

### 基础推理 / 追踪

来源：[`experiments/metrics.csv`](experiments/metrics.csv) 的 `phase1_fp32_baseline`，以及 [`experiments/backend_deep_bench.csv`](experiments/backend_deep_bench.csv) 的 `imgsz=640, batch=1`。

| 项目 | avg_fps | p95_ms | vram_peak_mb | gpu_used_mb |
|---|---:|---:|---:|---:|
| 追踪流水线 PyTorch FP32 | 77.009 | 18.416 | 56.1 | 884.1 |
| 纯检测 PyTorch FP32 | 98.423 | 14.461 | 71.3 | 908.1 |
| 纯检测 PyTorch FP16 | 93.767 | 13.627 | 66.8 | 912.1 |
| 纯检测 ORT CUDA FP32 | 67.995 | 15.960 | 59.7 | 986.1 |
| 纯检测 ORT CPU FP32 | 30.976 | 35.828 | 59.7 | 908.1 |

全程中央遮挡（[`experiments/robustness_quality.csv`](experiments/robustness_quality.csv)）：平均每帧人数 `1.348 → 0.08`。

### 分辨率对照（batch=1，纯检测）

来源：[`experiments/backend_deep_bench.csv`](experiments/backend_deep_bench.csv)

| imgsz | PyTorch FP32 | PyTorch FP16 | ORT CUDA FP32 | ORT CPU FP32 |
|---|---:|---:|---:|---:|
| 320 | 94.454 | 94.828 | 139.688 | 92.101 |
| 480 | 97.646 | 89.286 | 102.415 | 53.320 |
| 640 | 98.423 | 93.767 | 67.995 | 30.976 |

### Batch 与 IO Binding（imgsz=640）

| batch | PyTorch FP32 | ORT CUDA session.run | ORT CUDA IO Binding |
|---|---:|---:|---:|
| 1 | 98.494 | 66.580 | 63.658 |
| 4 | 222.789 | 70.599 | 66.509 |
| 8 | 256.997 | 74.277 | 70.749 |

batch=8 时 `gpu_used_mb`：PyTorch 1064.1，ORT run 1480.1，IO Binding 1544.1。4GB 显存未 OOM。

图：[`outputs/bench_resolution_fps.png`](outputs/bench_resolution_fps.png)、[`outputs/bench_batch_iobinding.png`](outputs/bench_batch_iobinding.png)

### ByteTrack 遮挡消融

来源：[`experiments/tracking_ablation.csv`](experiments/tracking_ablation.csv)。无 MOT 真值，ID switch 为 IoU 代理指标。

| tracker | condition | ID switch proxy | ReID 帧均值 | 平均轨迹数 | avg_fps | gpu_used_mb |
|---|---|---:|---:|---:|---:|---:|
| default | none | 0 | - | 1.348 | 84.684 | 884.1 |
| default | intermittent_occlude | 0 | 0.6 | 0.792 | 88.639 | 898.1 |
| occlude | intermittent_occlude | 1 | 0.8 | 0.732 | 84.286 | 902.1 |
| strict | intermittent_occlude | 2 | 1.2 | 0.780 | 83.140 | 926.1 |
| default | dark_noise | 0 | - | 1.112 | 58.127 | 930.1 |

图：[`outputs/tracking_ablation.png`](outputs/tracking_ablation.png)。遮挡闭环演示：[`outputs/loop_track_occlude.mp4`](outputs/loop_track_occlude.mp4)。

### NLU 扩充评测

来源：[`experiments/nlu_eval_results.csv`](experiments/nlu_eval_results.csv)，语料 67 条。

| 项目 | 实测 |
|---|---|
| 规则解析总体准确率 | 67/67 = 100% |
| 旧 13 条回归 | 13/13 |
| Crash Rate | 0% |
| 单条平均延迟 | 0.0350 ms |
| 期望降级样本的安全待机率 | 100% |
| 无 API Key / 模拟超时回退 | 成功（`rules_fallback`） |
| 真实 LLM 对照 | 未跑（无 `EDGELOOP_API_KEY`） |

图：[`outputs/nlu_accuracy_by_cat.png`](outputs/nlu_accuracy_by_cat.png)。这是封闭集准确率，不能外推成开放域中文理解已经解决。

解读时注意：

- 640 上 YOLO11n 的 FP16（93.767 FPS）没有超过 FP32（98.423 FPS），不要写成“量化必然更快”。
- ORT CUDA 在 320 上更快（139.688），在 640 上更慢（67.995）。导出成功不等于自动加速。
- IO Binding 在本实现里没有超过普通 `session.run()`。
- TensorRT 未纳入主结果：当前环境缺少 TensorRT 运行库。

## 指令示例

- `找到人`
- `追踪行人`
- `统计画面中的人`
- `导航到左边区域并寻找人`
- 无法解析的句子会降级为待机，系统不崩溃

可选 LLM：设置环境变量 `EDGELOOP_API_KEY`，运行时加 `--backend llm`。API 失败会自动退回规则解析。

## 目录

- `src/edge_loop/`：感知、指令、状态机、可视化
- `scripts/`：基线、导出、评测
- `tests/`：NLU 与状态机单元测试
- `experiments/`：CSV 实验记录与 `UPGRADE_REPORT.md`
- `outputs/`：演示视频与图表
- `env_report.txt`：环境冻结记录

## 未来可扩展方向

当前输出停在可视化状态机。若后续接入真机或仿真，可在不改检测/NLU 核心的前提下预留 ROS2 话题桥接，例如：

- 订阅 `/image_raw`（`sensor_msgs/Image`）替代本地 `FrameSource`
- 发布检测框 `/detections`、锁定目标 `/track/target`、状态机模式 `/edgeloop/mode`
- 将 `NAVIGATE` / `TRACK` 转为 `/cmd_vel` 或导航目标，而不是直接假装已经有底盘

这只是接口预留，**尚未实现，也没有在 Jetson 或实体机器人上验证**。
