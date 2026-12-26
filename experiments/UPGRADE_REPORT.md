# EdgeLoop 深度补强实验报告

测试机器：Windows + RTX 3050 Laptop 4GB。  
解释器：`.venv\Scripts\python.exe`（PyTorch 2.6.0+cu124，ONNX Runtime GPU 1.20.2）。  
测试视频：`data/videos/people_count.mp4`。  
所有数字均来自本机实测 CSV，未做平滑或挑选最好一次以外的修饰。`vram_peak_mb` 是 PyTorch 张量分配峰值；`gpu_used_mb` 来自 `torch.cuda.mem_get_info()`，更接近整卡占用。

未提供手机拍摄视频，因此任意路径验证使用了本机绝对路径  
`c:\Users\lin\Desktop\next program\data\videos\people_count.mp4`，输出 `outputs/phone_path_smoke.mp4`。  
未设置 `EDGELOOP_API_KEY`，因此**没有**真实 LLM 分数。

---

## 1. ONNX Runtime 为何在 640 上慢于 PyTorch

数据文件：[`experiments/backend_deep_bench.csv`](backend_deep_bench.csv)

### 分辨率对照（batch=1，纯检测）

| imgsz | PyTorch FP32 FPS | PyTorch FP16 FPS | ORT CUDA FP32 FPS | ORT CPU FP32 FPS |
|---|---:|---:|---:|---:|
| 320 | 94.454 | 94.828 | **139.688** | 92.101 |
| 480 | 97.646 | 89.286 | **102.415** | 53.320 |
| 640 | **98.423** | 93.767 | 67.995 | 30.976 |

640 分辨率下，ORT CUDA 的 `gpu_used_mb` 为 986.1，PyTorch FP32 为 908.1。

### Batch 与 IO Binding（imgsz=640，动态 batch ONNX）

| batch | PyTorch FP32 图像FPS | ORT CUDA `session.run` | ORT CUDA IO Binding |
|---|---:|---:|---:|
| 1 | 98.494 | 66.580 | 63.658 |
| 4 | 222.789 | 70.599 | 66.509 |
| 8 | 256.997 | 74.277 | 70.749 |

batch=8 时整卡占用：PyTorch 1064.1 MB，ORT CUDA run 1480.1 MB，IO Binding 1544.1 MB。4GB 显存未 OOM。

图表：

- [`outputs/bench_resolution_fps.png`](../outputs/bench_resolution_fps.png)
- [`outputs/bench_batch_iobinding.png`](../outputs/bench_batch_iobinding.png)

### 根因判断（基于上述实测，而非先验口号）

1. **“ORT 一定更快”不成立，而且和分辨率有关。** 320/480 上 ORT CUDA 更快，640 上反而更慢。原先看到的 68.6 vs 96.0，是 640 + YOLO11n 这一特定工作点，不是后端的普遍排序。
2. **IO Binding 没有消除 640 差距。** 本实现仍在 CPU 做 resize/normalize，再把输入绑到 CUDA；IO Binding 的 FPS 还略低于普通 `session.run()`。说明当前瓶颈不只是一次 H2D 拷贝。
3. **加大 batch 后 PyTorch 吞吐明显上升，ORT 几乎不涨。** batch 从 1 到 8，PyTorch 从 98.5 升到 257.0 图像FPS，ORT CUDA 只从 66.6 升到 74.3。动态 batch 图在 ORT 1.20.2 CUDA EP 上没有把计算密度转化成吞吐。更可能的原因是：小模型在 640 下 kernel 启动/调度开销占比高，加上当前 ORT CUDA 路径没有吃到与 PyTorch 同级的卷积实现/融合。

---

## 2. 遮挡追踪消融与状态机容错

数据文件：[`experiments/tracking_ablation.csv`](tracking_ablation.csv)

无 MOT 真值，下列是可复现代理指标：相邻/遮挡前后框 IoU 匹配后的 ID 是否变化、遮挡结束后重新匹配所需帧数、平均每帧 person 轨迹数。

| tracker | condition | ID switch proxy | ReID 帧均值 | 平均轨迹数 | FPS | gpu_used_mb |
|---|---|---:|---:|---:|---:|---:|
| default | none | 0 | - | 1.348 | 84.684 | 884.1 |
| occlude | none | 1 | - | 1.288 | 82.500 | 884.1 |
| strict | none | 0 | - | 1.356 | 85.852 | 894.1 |
| default | intermittent_occlude | 0 | 0.6 | 0.792 | 88.639 | 898.1 |
| occlude | intermittent_occlude | 1 | 0.8 | 0.732 | 84.286 | 902.1 |
| strict | intermittent_occlude | 2 | 1.2 | 0.780 | 83.140 | 926.1 |
| default | dark_noise | 0 | - | 1.112 | 58.127 | 930.1 |
| occlude | dark_noise | 0 | - | 1.072 | 58.405 | 884.1 |
| strict | dark_noise | 0 | - | 1.068 | 58.651 | 888.1 |

图表：[`outputs/tracking_ablation.png`](../outputs/tracking_ablation.png)

状态机已增加 `OCCLUDED`：锁定目标丢失后保留 `locked_id` 与虚线 ghost 框，倒计时 30 帧，超时再回 `SEARCH`。  
闭环日志见 `scripts/run_closed_loop.py` 输出；遮挡演示视频：[`outputs/loop_track_occlude.mp4`](../outputs/loop_track_occlude.mp4)。

对照上一轮“全程中央遮挡”结果：平均每帧人数从 1.35 掉到 0.08。本轮间歇遮挡（每 50 帧遮 20 帧）只把平均轨迹数降到约 0.79，说明**遮挡占空比**比“有没有遮挡”更决定指标。

把 `track_buffer` 提到 90 的 occlude 配置，在本视频上并没有优于默认参数，间歇遮挡下 ID switch proxy 还从 0 变成 1。参数“看起来更耐遮挡”不等于实测更好。

---

## 3. NLU 65+ 评测与降级

语料：[`experiments/nlu_benchmark_60.jsonl`](nlu_benchmark_60.jsonl)，共 **67** 条。  
明细：[`experiments/nlu_eval_results.csv`](nlu_eval_results.csv)  
图表：[`outputs/nlu_accuracy_by_cat.png`](../outputs/nlu_accuracy_by_cat.png)

| 项目 | 实测 |
|---|---|
| 规则解析总体准确率 | 67/67 = 100% |
| 旧 13 条回归 | 13/13 |
| Crash Rate | 0% |
| 单条平均延迟 | 0.035 ms |
| 期望降级样本的安全待机率 | 100% |
| 无 API Key 时 `parse_llm` 回退 | 成功，intent=track |
| 模拟 API 失败/超时回退 | 成功，intent=count |
| 真实 LLM 对照 | 未跑（无 `EDGELOOP_API_KEY`） |

必须同时说明：这 67 条是按当前规则 schema 编写的封闭集，100% 只说明规则覆盖了设计内句式，**不能**外推成开放域中文理解已经解决。错字样本里，未登录的“寻早/停只”被安全降级为 unknown，而不是被猜成某个动作。

---

## 4. 新增图表与演示产物

| 文件 | 内容 |
|---|---|
| `outputs/bench_resolution_fps.png` | 分辨率-后端 FPS 折线 |
| `outputs/bench_batch_iobinding.png` | Batch 与 IO Binding 柱状图 |
| `outputs/tracking_ablation.png` | 追踪消融 |
| `outputs/nlu_accuracy_by_cat.png` | NLU 分类准确率 |
| `outputs/loop_track_occlude.mp4` | 遮挡闭环演示 |
| `outputs/phone_path_smoke.mp4` | 绝对路径输入演示 |

原入口 [`scripts/run_demo.py`](../scripts/run_demo.py) 未改。任意本地视频：

```powershell
.\.venv\Scripts\python.exe src\edge_loop\app.py --source path\to\phone.mp4 --command "追踪行人" --run-id phone_demo
```

---

## 5. 三条答辩用工程发现

1. **导出 ONNX 并打开 CUDA EP，不等于端侧加速。** 同一 YOLO11n，320 上 ORT CUDA 139.7 FPS，高于 PyTorch 的 94.5；到 640 却变成 68.0 vs 98.4。只报一个分辨率会得出相反结论。
2. **IO Binding 和更大 batch 没有自动救活 ORT。** 640 下 IO Binding 仍慢于 `session.run()`；batch=8 时 PyTorch 吞吐升到 257 FPS，ORT CUDA 仍停在 74 FPS 附近。优化手段必须单独测，不能按教科书默认生效。
3. **遮挡结论取决于遮挡怎么加，追踪“加强参数”也可能更差。** 全程遮挡几乎检不出人；间歇遮挡仍能较快重识别。把 ByteTrack `track_buffer` 提到 90，在本段视频上没有赢默认配置。状态机的 `OCCLUDED` 缓冲解决的是控制层抖动，替代不了检测器在重度遮挡下的漏检。
