# %%
# ============================================================================
# Mini AIOps - 完整的智能运维仿真流水线
# Mini AIOps - Full Intelligent Operations Simulation Pipeline
# ============================================================================
#
# 这个脚本将 MLOps（模型训练/监控）与 AIOps（LLM 智能分析）结合，
# 演示企业级智能运维的完整闭环：
# This script combines MLOps (model training/monitoring) with AIOps (LLM analysis)
# to demonstrate the full closed-loop of enterprise intelligent operations:
#
#   1. Prometheus  → 采集 CPU 时序指标
#   2. ELK         → 采集 K8s 服务日志
#   3. MLflow      → 运行异常检测模型，输出异常数据
#   4. LLM         → 融合多源数据，生成人类可读的异常分析报告
#
# 【知识点】什么是 AIOps？
# AIOps (Artificial Intelligence for IT Operations) 是 Gartner 提出的概念，
# 核心思想是用 AI 技术自动化运维中的"感知→分析→决策"环节：
# - 感知: 从监控系统中采集数据（指标、日志、链路追踪）
# - 分析: 用 ML 模型检测异常，用 LLM 分析根因
# - 决策: 自动生成处置建议或触发自愈动作
#
# 传统的运维依赖人工经验判断，AIOps 让这个过程更快速、更准确、更可扩展。
# ============================================================================

import numpy as np
import pandas as pd
import datetime
import os
import pickle
import glob
import json

from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from llm import OllamaLLM


# ============================================================================
# 1. 模拟 ELK: 日志数据源 (Log Data Source)
# ============================================================================
#
# 【知识点】什么是 ELK？
# ELK 是三个开源项目的首字母缩写：
#   - Elasticsearch: 分布式搜索和分析引擎（存储和检索日志）
#   - Logstash: 日志收集和解析管道（ETL）
#   - Kibana: 数据可视化仪表盘
#
# 在 AIOps 中，ELK 的日志数据与 Prometheus 的指标数据互补：
# - 指标 (Metrics): 数值型，回答"出了什么问题？"（如 CPU 飙升到 95%）
# - 日志 (Logs): 文本型，回答"为什么出问题？"（如 OOM Killer 终止了进程）
#
# 两者的关联分析是 AIOps 的核心能力之一。
# ============================================================================
class MockELK:
    """Simulate ELK stack producing K8s service logs"""

    # 【知识点】日志模板
    # 真实系统中的日志遵循固定格式（如 JSON、syslog），
    # 但内容根据运行状态不同而变化。这里用模板 + 随机选择来模拟。
    NORMAL_LOGS = [
        "GET /api/v1/health 200 OK 12ms",
        "POST /api/v1/data 201 Created 45ms",
        "GET /api/v1/metrics 200 OK 8ms",
        "Scheduled job completed successfully",
        "Database connection pool healthy: 10/10 active",
        "Cache hit ratio: 94.2%",
        "Pod payment-service-7b8f9 ready on node worker-3",
    ]

    ANOMALOUS_LOGS = [
        "OOM Killer invoked: process java killed, consumed 3.8GB",
        "ERROR: Database connection timeout after 30s, pool exhausted",
        "CRITICAL: Pod payment-service-7b8f9 OOMKilled on node worker-3",
        "WARN: Memory pressure detected on node worker-3: alloc stall",
        "ERROR: Thread pool rejected 47 requests in last 60s",
        "CRITICAL: Liveness probe failed for payment-service-7b8f9",
    ]

    def fetch_logs(self, n_normal: int = 5, n_anomaly: int = 0) -> list[str]:
        """Fetch simulated log entries

        【知识点】结构化日志 vs 非结构化日志
        - 结构化日志: 每行是 JSON，字段固定，机器易解析
          {"level":"ERROR","msg":"OOM Killed","ts":"2024-01-01T00:00:00"}
        - 非结构化日志: 纯文本，人类可读但机器难解析
          ERROR: OOM Killer invoked at 2024-01-01

        LLM 的优势在于能理解非结构化文本，无需预先定义解析规则。
        这使得 AIOps 系统能处理格式不统一的日志源。
        """
        logs = []
        for _ in range(n_normal):
            log = np.random.choice(self.NORMAL_LOGS)
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            logs.append(f"[{ts}] INFO {log}")
        for _ in range(n_anomaly):
            log = np.random.choice(self.ANOMALOUS_LOGS)
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            logs.append(f"[{ts}] {log}")
        return logs


# ============================================================================
# 2. 模拟 Prometheus: 指标数据源 (Metrics Data Source)
# ============================================================================
#
# 复用 mini_mlops.py 中的设计，这里简化为只提供数据采集功能。
# ============================================================================
class MockPrometheus:
    """Simulate Prometheus producing CPU time-series metrics"""

    def __init__(self):
        self.history_data = pd.DataFrame(columns=["ts", "cpu"])
        self.history_stream = self.history_data.copy()

    def fetch_new_metrics(self, batch_size=50):
        """Fetch a batch of new CPU metrics with optional anomaly injection"""
        start_time = datetime.datetime.now()
        new_timestamps = pd.date_range(start=start_time, periods=batch_size, freq="min")

        new_values = np.random.normal(30, 5, batch_size)

        # 30% chance to inject an anomaly spike
        anomaly_injected = False
        if np.random.rand() > 0.7:
            anomaly_idx = np.random.randint(0, batch_size)
            new_values[anomaly_idx] = 95.0
            anomaly_injected = True
            print(f" [Prometheus] Anomaly injected at index {anomaly_idx}")

        new_batch = pd.DataFrame({"ts": new_timestamps, "cpu": new_values})
        self.history_data = pd.concat([self.history_data, new_batch], ignore_index=True)

        if len(self.history_data) > 300:
            self.history_stream = self.history_data.tail(300).copy()
        else:
            self.history_stream = self.history_data.copy()

        return self.history_stream, anomaly_injected

    @staticmethod
    def compute_features(df):
        """Compute sliding window features from raw CPU metrics"""
        cpu = df["cpu"]
        features = pd.DataFrame({
            "cpu": cpu,
            "cpu_rolling_mean_5": cpu.rolling(window=5, min_periods=1).mean(),
            "cpu_rolling_std_5": cpu.rolling(window=5, min_periods=1).std().fillna(0),
            "cpu_rolling_mean_15": cpu.rolling(window=15, min_periods=1).mean(),
        })
        return features


# ============================================================================
# 3. 模拟 MLflow: 实验追踪 & 模型注册 (Experiment Tracking & Model Registry)
# ============================================================================
class MiniMLflow:
    """Simulate MLflow experiment tracking and model registry"""

    def __init__(self):
        self.experiment_logs = []
        self.model_registry = {}
        self.anomaly_records = []

    def log_experiment(self, version, metrics, params):
        log_entry = {
            "version": version,
            "timestamp": datetime.datetime.now(),
            "metrics": metrics,
            "params": params,
        }
        self.experiment_logs.append(log_entry)
        print(f" [MLflow] Logged v{version}: acc={metrics['accuracy']:.2%} f1={metrics['f1']:.2%}")

    def save_model(self, version, model):
        filename = f"model_v{version}.pkl"
        with open(filename, "wb") as f:
            pickle.dump(model, f)
        self.model_registry[version] = filename
        print(f" [MLflow] Model v{version} saved to {filename}")

    def get_latest_model(self):
        if not self.model_registry:
            return None
        latest_v = max(self.model_registry.keys())
        with open(self.model_registry[latest_v], "rb") as f:
            return pickle.load(f)

    def log_anomalies(self, version, anomaly_data):
        """Record detected anomaly data for LLM analysis

        【知识点】异常数据的结构化记录
        在 AIOps 中，异常检测结果需要被结构化记录，以便：
        1. LLM 分析: 提供上下文信息（什么时间、什么指标、多严重）
        2. 告警去重: 避免同一问题重复报警
        3. 根因关联: 将指标异常与日志事件关联起来
        """
        self.anomaly_records.append({
            "version": version,
            "timestamp": datetime.datetime.now().isoformat(),
            "anomalies": anomaly_data,
        })


# ============================================================================
# 4. AIOps Pipeline: 完整的智能运维流水线
# ============================================================================
#
# 【知识点】AIOps 流水线 vs MLOps 流水线
# MLOps 关注的是"模型的生命周期"（训练→评估→部署→监控）
# AIOps 关注的是"运维问题的生命周期"（检测→分析→定位→处置）
#
# 本脚本将两者串联：
#   MLOps 部分: 用 ML 模型检测异常（"出了什么问题"）
#   AIOps 部分: 用 LLM 分析根因（"为什么出问题，怎么处理"）
# ============================================================================
class MiniAIOpsPipeline:
    """Full AIOps pipeline: detect anomalies with ML, analyze with LLM"""

    def __init__(self, prometheus: MockPrometheus, elk: MockELK, mlflow: MiniMLflow, llm: OllamaLLM):
        self.prometheus = prometheus
        self.elk = elk
        self.mlflow = mlflow
        self.llm = llm
        self.version_counter = 0

    def run(self):
        """Execute one full AIOps pipeline cycle"""
        self.version_counter += 1
        print(f"\n{'='*60}")
        print(f" AIOps Pipeline Run #{self.version_counter}")
        print(f"{'='*60}")

        # ---- Step 1: Data Collection ----
        # 【知识点】多源数据采集
        # AIOps 的第一步是从多个监控系统中采集数据。
        # 真实环境中，这些数据来自不同的系统，格式各异，时间戳可能不对齐。
        # 这里我们同步采集指标和日志，简化了时间对齐问题。
        print("\n[Step 1] Collecting data from multiple sources...")

        data, anomaly_injected = self.prometheus.fetch_new_metrics()
        features = MockPrometheus.compute_features(data)
        X = features.values

        # Fetch logs: if anomaly was injected, include some error logs
        n_anomaly_logs = 2 if anomaly_injected else 0
        logs = self.elk.fetch_logs(n_normal=5, n_anomaly=n_anomaly_logs)

        print(f"  Prometheus: {len(data)} metric points collected")
        print(f"  ELK: {len(logs)} log entries collected ({n_anomaly_logs} errors)")

        # ---- Step 2: Anomaly Detection (ML) ----
        # 【知识点】ML 模型在 AIOps 中的角色
        # ML 模型负责"信号检测"——从海量监控数据中找出异常点。
        # 这是 AIOps 的"眼睛"，但模型只能告诉你"哪里不对"，
        # 无法告诉你"为什么不对"——这需要 LLM 来分析。
        print("\n[Step 2] Running anomaly detection model...")

        true_labels = np.where(data["cpu"].values > 80, -1, 1)
        params = {"contamination": 0.05, "n_estimators": 100}
        model = IsolationForest(**params, random_state=42)
        model.fit(X)

        predictions = model.predict(X)
        acc = accuracy_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions, pos_label=-1, zero_division=0)
        recall = recall_score(true_labels, predictions, pos_label=-1, zero_division=0)
        f1 = f1_score(true_labels, predictions, pos_label=-1, zero_division=0)

        ml_metrics = {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}
        print(f"  Model metrics: acc={acc:.2%} prec={precision:.2%} rec={recall:.2%} f1={f1:.2%}")

        # ---- Step 3: Extract Anomaly Data ----
        # 【知识点】异常数据提取
        # 模型输出的是每个点的标签（1/-1），我们需要将其转化为
        # 人类和 LLM 可理解的结构化信息：
        # - 时间: 异常发生的时间点
        # - 指标值: 具体的 CPU 数值
        # - 上下文: 周围的正常值范围（帮助判断异常程度）
        print("\n[Step 3] Extracting anomaly data for LLM analysis...")

        anomaly_indices = np.where(predictions == -1)[0]
        anomaly_data = []
        for idx in anomaly_indices:
            cpu_val = data["cpu"].iloc[idx]
            ts_val = data["ts"].iloc[idx].strftime("%H:%M:%S")
            is_true_anomaly = cpu_val > 80
            anomaly_data.append({
                "timestamp": ts_val,
                "cpu_value": round(float(cpu_val), 2),
                "is_true_anomaly": bool(is_true_anomaly),
            })

        true_anomaly_count = sum(1 for a in anomaly_data if a["is_true_anomaly"])
        false_anomaly_count = len(anomaly_data) - true_anomaly_count
        print(f"  Detected {len(anomaly_data)} anomalies ({true_anomaly_count} true, {false_anomaly_count} false positive)")

        self.mlflow.log_experiment(self.version_counter, ml_metrics, params)
        self.mlflow.save_model(self.version_counter, model)
        self.mlflow.log_anomalies(self.version_counter, anomaly_data)

        # ---- Step 4: LLM Analysis ----
        # 【知识点】LLM 在 AIOps 中的角色
        # LLM 负责"根因分析"和"报告生成"——将分散的异常数据、日志、指标
        # 关联起来，生成人类可读的分析报告。
        #
        # LLM 的优势：
        # 1. 多源数据融合: 能同时理解数值指标和文本日志
        # 2. 上下文推理: 能从日志中推断因果关系（"OOM → 进程被杀 → 服务不可用"）
        # 3. 自然语言输出: 生成运维人员可直接理解和执行的报告
        #
        # LLM 的局限：
        # 1. 幻觉: 可能生成不存在的信息（需要用事实数据约束）
        # 2. 延迟: 推理速度比规则引擎慢（不适合实时告警）
        # 3. 不确定性: 同样的输入可能产生不同输出（temperature 控制可缓解）
        print("\n[Step 4] Generating LLM anomaly analysis report...")

        report = self._generate_report(data, anomaly_data, logs, ml_metrics)
        print(f"\n{'─'*60}")
        print(report)
        print(f"{'─'*60}")

        return report

    def _generate_report(self, data, anomaly_data, logs, ml_metrics):
        """Use LLM to generate an anomaly analysis report

        【知识点】Prompt Engineering for AIOps
        构建 LLM Prompt 是 AIOps 系统的关键设计点。一个好的 Prompt 需要：
        1. 角色设定: 告诉 LLM "你是运维专家"，约束输出风格
        2. 数据注入: 将实际的监控数据、日志、异常信息注入 Prompt
        3. 输出格式: 明确要求 LLM 按固定格式输出（便于后续解析）
        4. 分析框架: 引导 LLM 按"现象→根因→建议"的逻辑链分析

        这里的 Prompt 设计遵循"给事实、问分析、要建议"的三段式结构。
        """
        # Build the system prompt
        system_prompt = (
            "You are a senior Kubernetes SRE expert. "
            "Analyze the following monitoring data and generate a concise anomaly report.\n"
            "Your report MUST follow this exact format:\n"
            "1. **Summary**: One sentence describing the overall situation\n"
            "2. **Anomalies Detected**: List each anomaly with timestamp and value\n"
            "3. **Root Cause Analysis**: Based on metrics AND logs, explain the likely cause\n"
            "4. **Recommendations**: 2-3 actionable steps to resolve or investigate\n"
            "Keep the report concise and technical. Use English."
        )

        # Build the user prompt with actual data
        # 【知识点】数据序列化策略
        # LLM 无法直接读取 Python 对象，需要将数据序列化为文本。
        # 这里用 JSON 格式，因为它既机器可读又人类可读。
        # 注意：数据量不能太大，否则会超出 LLM 的上下文窗口。
        # 这里只传入异常点的数据（而非全部 300 条），控制 token 数量。
        cpu_stats = {
            "mean": round(float(data["cpu"].mean()), 2),
            "std": round(float(data["cpu"].std()), 2),
            "max": round(float(data["cpu"].max()), 2),
            "min": round(float(data["cpu"].min()), 2),
        }

        user_prompt = (
            f"## Monitoring Data\n"
            f"CPU Metrics Statistics: {json.dumps(cpu_stats)}\n"
            f"Total data points: {len(data)}\n"
            f"ML Model Metrics: accuracy={ml_metrics['accuracy']:.2%}, "
            f"precision={ml_metrics['precision']:.2%}, "
            f"recall={ml_metrics['recall']:.2%}, "
            f"f1={ml_metrics['f1']:.2%}\n\n"
            f"## Detected Anomalies\n"
            f"{json.dumps(anomaly_data, indent=2)}\n\n"
            f"## Recent Logs from ELK\n"
            + "\n".join(f"  - {log}" for log in logs)
        )

        try:
            report = self.llm.chat(system_prompt, user_prompt, temperature=0.2)
            return report
        except Exception as e:
            return f"[LLM Error] Failed to generate report: {e}"


# ============================================================================
# 5. 主程序：运行完整的 AIOps 仿真
# ============================================================================
if __name__ == "__main__":
    # ---- Initialize all components ----
    # 【知识点】组件初始化与依赖注入
    # 每个组件独立初始化，然后通过构造函数注入到 Pipeline 中。
    # 这种设计让组件可以独立测试和替换。
    print("Initializing AIOps components...")

    llm = OllamaLLM()
    prom = MockPrometheus()
    elk = MockELK()
    mlflow = MiniMLflow()

    # Check LLM connectivity before starting
    print("Checking LLM service...")
    if not llm.check_connection():
        print("ERROR: Ollama is not reachable! Please start Ollama first.")
        print("  Run: ollama serve")
        exit(1)
    print("LLM service OK!")

    pipeline = MiniAIOpsPipeline(prom, elk, mlflow, llm)

    # ---- Run 3 AIOps cycles ----
    # 【知识点】为什么只跑 3 轮而非 5 轮？
    # 因为每轮都要调用 LLM 推理，比纯 ML 训练慢很多。
    # 在实际 AIOps 系统中，LLM 分析通常是"按需触发"的：
    # - 检测到异常时才调用 LLM（节省计算资源）
    # - 正常情况下只运行 ML 模型（低延迟、低成本）
    reports = []
    for cycle in range(1, 4):
        report = pipeline.run()
        reports.append({"cycle": cycle, "report": report})

    # ---- Final Summary ----
    print(f"\n{'='*60}")
    print(" AIOps Pipeline Final Summary")
    print(f"{'='*60}")

    for log in mlflow.experiment_logs:
        v = log["version"]
        m = log["metrics"]
        print(f"v{v}: acc={m['accuracy']:.2%} prec={m['precision']:.2%} "
              f"rec={m['recall']:.2%} f1={m['f1']:.2%}")

    print(f"\nTotal anomaly records: {len(mlflow.anomaly_records)}")
    for rec in mlflow.anomaly_records:
        n_true = sum(1 for a in rec["anomalies"] if a["is_true_anomaly"])
        n_false = len(rec["anomalies"]) - n_true
        print(f"  v{rec['version']}: {len(rec['anomalies'])} detected "
              f"({n_true} true, {n_false} false positive)")

    # Cleanup model files
    for f in glob.glob("model_v*.pkl"):
        os.remove(f)
    print("\n[System] Cleanup complete.")

# %%
