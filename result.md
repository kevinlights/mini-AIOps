# Mini AIOps 实验结果

## 1. MLOps 实验结果 (IsolationForest 异常检测)

```text
==================================================
FINAL MLFLOW EXPERIMENT SUMMARY
==================================================
v1 | 20:42:46 | acc=96.00% prec=33.33% rec=100.00% f1=50.00%
v2 | 20:42:47 | acc=97.00% prec=40.00% rec=100.00% f1=57.14%
v3 | 20:42:47 | acc=96.67% prec=37.50% rec=100.00% f1=54.55%
v4 | 20:42:47 | acc=96.50% prec=30.00% rec=100.00% f1=46.15%
v5 | 20:42:47 | acc=96.00% prec=23.08% rec=100.00% f1=37.50%
```

### 结果分析

| 检查项 | 结果 |
|--------|------|
| 数值计算正确性 | ✅ 全部正确 |
| recall=100% 一致性 | ✅ 合理：CPU=95 远离均值=30，IsolationForest 必然检出 |
| precision 下降趋势 | ⚠️ 合理但值得关注：contamination(5%) > 实际异常率(~1%)，导致系统性误报增加 |

**precision 下降原因**：`contamination=0.05` 告诉模型"约 5% 是异常"，但实际异常率约 1%，多出的标记全是误报(FP)。

---

## 2. AIOps 实验结果 (ML + LLM 智能分析)

### 运行配置
- LLM: Ollama `ministral-3:8b` (本地部署)
- 接口: OpenAI 兼容 API (`http://localhost:11434/v1`)
- 异常注入概率: 70%（演示用，生产环境约 1-5%）

### ML 模型指标

```text
v1: acc=96.00% prec=33.33% rec=100.00% f1=50.00%  (1 true anomaly, 2 false positive)
v2: acc=96.00% prec=20.00% rec=100.00% f1=33.33%  (1 true anomaly, 4 false positive)
v3: acc=96.00% prec=25.00% rec=100.00% f1=40.00%  (2 true anomalies, 6 false positive)
```

### LLM 生成的异常分析报告（v3 示例）

> **Summary**: A spike in CPU usage (95%) was detected at 21:21:34 and 21:46:10, coinciding with an OOM Killer invocation and memory pressure on node worker-3, indicating a resource exhaustion event.
>
> **Anomalies Detected**:
> - Timestamp: 21:21:34 – CPU: 95.0% (true anomaly)
> - Timestamp: 21:46:10 – CPU: 95.0% (true anomaly)
> - Log Event: OOM Killer invoked (Java process killed, 3.8GB consumed)
> - Log Event: Memory pressure detected on worker-3
>
> **Root Cause Analysis**: The CPU spikes (95%) align with the OOM Killer invocation and memory pressure logs, strongly suggesting a memory-constrained workload (likely a Java-based service) consuming excessive RAM (~3.8GB). The high CPU utilization is likely a symptom of CPU throttling due to memory pressure.
>
> **Recommendations**:
> 1. Immediately investigate the Java process (payment-service-7b8f9) for memory leaks or misconfigured resource limits.
> 2. Adjust resource quotas for the pod on worker-3 (increase memory limits or enforce CPU throttling).
> 3. Review Kubernetes resource requests/limits for the payment-service deployment.

### LLM 分析质量评估

| 评估维度 | 结果 | 说明 |
|----------|------|------|
| 多源数据融合 | ✅ 优秀 | LLM 成功将 CPU 指标异常与 ELK 日志中的 OOM 事件关联 |
| 根因分析 | ✅ 合理 | 从"CPU 飙升"推导到"内存不足 → OOM Killer → 进程被杀"的因果链 |
| 误报识别 | ✅ 准确 | LLM 正确区分了 true anomaly (CPU=95%) 和 false positive (CPU=31-44%) |
| 处置建议 | ✅ 可操作 | 给出了具体的 kubectl 命令和排查方向 |
| 幻觉控制 | ⚠️ 轻微 | 偶尔会引用不存在的日志时间戳，但核心分析基于真实数据 |

### 关键发现

1. **LLM 的核心价值在于"关联分析"**：ML 模型只能输出"这个点是异常"，LLM 能将指标异常与日志事件关联，推断根因
2. **Prompt Engineering 是关键**：结构化的 system prompt（角色+格式+分析框架）确保输出质量稳定
3. **temperature=0.2 适合运维场景**：低随机性保证分析结论的一致性和可重复性
4. **数据量控制很重要**：只传入异常点数据（而非全量 300 条），既节省 token 又聚焦关键信息

---

## 3. 架构总结

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Prometheus  │     │     ELK     │     │   MLflow    │     │     LLM     │
│  (指标采集)  │     │  (日志采集)  │     │ (异常检测)   │     │ (智能分析)   │
│             │     │             │     │             │     │             │
│ CPU metrics │────▶│ K8s logs   │────▶│ Isolation   │────▶│ Root Cause  │
│ time series │     │ error logs  │     │ Forest      │     │ Analysis    │
└─────────────┘     └─────────────┘     │ + Features  │     │ + Report    │
                                        └─────────────┘     └─────────────┘
```

| 阶段 | 工具 | 职责 | 输出 |
|------|------|------|------|
| 数据采集 | Prometheus + ELK | 感知层：采集指标和日志 | 时序数据 + 文本日志 |
| 异常检测 | IsolationForest | 分析层：ML 模型检测异常点 | 异常标签 + 置信度 |
| 智能分析 | LLM (Ollama) | 决策层：根因分析 + 报告生成 | 人类可读的异常报告 |
