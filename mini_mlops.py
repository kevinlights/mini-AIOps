# %%
# ============================================================================
# Mini MLOps - MLOps 核心概念仿真实验
# Mini MLOps - MLOps Core Concepts Simulation
# ============================================================================
#
# 这个脚本模拟了企业级 MLOps 流水线的核心环节。
# This script simulates the core components of an enterprise MLOps pipeline.
#
# 整体架构分为 4 个模块：
# The overall architecture consists of 4 modules:
#
#   1. MiniMLflow      → 模拟 MLflow（实验追踪 & 模型版本管理）
#   2. MockPrometheus   → 模拟 Prometheus（监控数据采集）
#   3. MiniAirflowPipeline → 模拟 Airflow（调度流水线）
#   4. 主程序           → 将以上组件串联成持续训练循环
#
# 数据流向：
# Data flow:
#   Prometheus(采集数据) → Feature Engineering(特征工程) → IsolationForest(模型训练)
#   → Evaluation(评估) → Monitoring(监控对比) → MLflow(记录&注册) → Inference(推理)
# ============================================================================

import numpy as np
import pandas as pd
import datetime
import os
import pickle
import glob
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# %%
# ============================================================================
# 1. 模拟 MLflow: 模型仓库与实验追踪 (Experiment Tracking & Model Registry)
# ============================================================================
#
# 【知识点】什么是 MLflow？
# MLflow 是 Databricks 开源的 ML 生命周期管理平台，核心功能包括：
#   - Experiment Tracking: 记录每次训练的参数、指标、产出物
#   - Model Registry: 版本化管理训练好的模型，支持模型的生命周期（Staging→Production）
#   - Model Serving: 将模型部署为在线服务
#
# 这里我们用纯 Python 类模拟其核心功能，帮助理解原理。
# ============================================================================
class MiniMLflow:
    """模拟 MLflow 的实验管理功能"""

    def __init__(self):
        # experiment_logs: 实验日志列表，每条记录包含版本号、时间戳、指标、参数
        # 对应真实 MLflow 中的 mlflow.log_param() / mlflow.log_metric()
        self.experiment_logs = []

        # model_registry: 模型注册表，key=版本号, value=模型文件路径
        # 对应真实 MLflow 中的 Model Registry，支持版本化存储和阶段管理
        self.model_registry = {}

    def log_experiment(self, version, metrics, params):
        """记录实验参数和指标

        【知识点】为什么要记录参数和指标？
        - 参数 (params): 训练时的超参数，如 contamination、n_estimators
          记录参数是为了实验可复现——知道某个模型是用什么配置训练出来的
        - 指标 (metrics): 模型的表现评估，如 accuracy、f1
          记录指标是为了实验可比较——快速找出哪个版本的模型效果最好
        """
        log_entry = {
            "version": version,
            "timestamp": datetime.datetime.now(),
            "metrics": metrics,
            "params": params,
        }
        self.experiment_logs.append(log_entry)
        print(f" [MLflow] Logged Version {version}: Metrics={metrics}")

    def save_model(self, version, model):
        """保存模型到注册表

        【知识点】模型为什么要版本化管理？
        在生产环境中，模型会不断迭代。版本化管理让我们可以：
        - 回滚: 新模型表现不好时，快速切回旧版本
        - A/B 测试: 同时部署多个版本，对比线上效果
        - 审计: 追溯某个时间点的模型行为

        【知识点】什么是 pickle？
        Python 的对象序列化工具，可以把内存中的 Python 对象
        （如训练好的 sklearn 模型）保存为 .pkl 文件，之后可以反序列化恢复。
        生产环境中更常用 ONNX、PMML 等跨语言格式。
        """
        filename = f"model_v{version}.pkl"
        with open(filename, "wb") as f:
            pickle.dump(model, f)
        self.model_registry[version] = filename
        print(f" [MLflow] Model v{version} saved to {filename}")

    def get_latest_model(self):
        """获取最新版本的模型进行推理

        【知识点】模型推理 (Inference) vs 模型训练 (Training)
        - 训练: 用历史数据学习模式，产出模型（计算密集，离线执行）
        - 推理: 用训练好的模型对新数据做预测（低延迟，在线执行）
        这个方法模拟了"从模型仓库取出最新生产版本"的动作。
        """
        if not self.model_registry:
            return None
        latest_v = max(self.model_registry.keys())
        with open(self.model_registry[latest_v], "rb") as f:
            return pickle.load(f)


# %%
# ============================================================================
# 2. 模拟 Prometheus: 数据源 (Data Source)
# ============================================================================
#
# 【知识点】什么是 Prometheus？
# Prometheus 是云原生领域最流行的监控系统，核心概念：
#   - Pull 模式: 主动抓取 (scrape) 各服务的指标数据
#   - 时间序列数据库: 所有指标都带时间戳存储
#   - PromQL: 专门的查询语言，用于聚合和筛选指标
#
# 在 MLOps 场景中，Prometheus 的数据有两个用途：
#   1. 作为模型训练的数据源（本脚本的用法）
#   2. 监控模型服务的健康状态（推理延迟、错误率等）
# ============================================================================
class MockPrometheus:
    """模拟 Prometheus 数据库，持续产生带时间戳的监控指标"""

    def __init__(self):
        # history_data: 完整历史数据，持续追加（模拟 Prometheus 的长期存储）
        self.history_data = pd.DataFrame(columns=["ts", "cpu"])
        # history_stream: 滑动窗口数据，只保留最近 300 条（模拟实时数据流）
        self.history_stream = self.history_data.copy()

    def fetch_new_metrics(self, batch_size=50):
        """抓取一批新的 CPU 使用率数据，并模拟异常注入

        【知识点】时序监控数据的特点
        监控数据是典型的时间序列 (Time Series)，每条记录包含：
        - 时间戳 (timestamp): 数据产生的时间
        - 指标值 (metric value): 如 CPU 使用率、内存占用、QPS 等

        【知识点】正态分布模拟正常数据
        np.random.normal(30, 5, batch_size) 生成均值为 30、标准差为 5 的正态分布数据。
        正态分布假设：正常状态下，CPU 使用率围绕均值波动，
        约 68% 的值在 [25, 35] 范围内，约 95% 在 [20, 40] 范围内。
        """
        start_time = datetime.datetime.now()

        # pd.date_range: 生成等间隔的时间序列
        # start=起始时间, periods=数量, freq="min"=每分钟一个点
        # 这模拟了 Prometheus 每分钟采集一次 CPU 指标的场景
        new_timestamps = pd.date_range(start=start_time, periods=batch_size, freq="min")

        # 生成正常数据: 均值 30%, 标准差 5%
        new_values = np.random.normal(30, 5, batch_size)

        # 【知识点】异常注入 (Anomaly Injection)
        # 在真实环境中，异常是自然发生的。但在实验/测试中，我们需要主动制造异常
        # 来验证检测算法是否有效。这就是"异常注入"。
        # 这里用 30% 的概率随机将某个数据点设为 95%（模拟 CPU 飙升）
        if np.random.rand() > 0.7:
            anomaly_idx = np.random.randint(0, batch_size)
            new_values[anomaly_idx] = 95.0
            print(
                f" [Prometheus] !!! Alert: Anomaly injected at index {anomaly_idx} !!!"
            )

        # 将新数据追加到历史记录中
        # pd.concat 类似 SQL 的 UNION，将两个 DataFrame 纵向拼接
        # ignore_index=True: 重新生成连续的行索引
        new_batch = pd.DataFrame({"ts": new_timestamps, "cpu": new_values})
        self.history_data = pd.concat([self.history_data, new_batch], ignore_index=True)

        # 【知识点】滑动窗口 (Sliding Window)
        # 只保留最近 300 条数据，而不是无限累积。原因：
        # 1. 内存效率: 避免数据量无限增长
        # 2. 时效性: 旧数据的分布可能已不代表当前状态（概念漂移）
        # 3. 训练效率: 更小的数据集训练更快
        # tail(300) 取最后 300 行，类似 Prometheus 的 retention 策略
        if len(self.history_data) > 300:
            self.history_stream = self.history_data.tail(300).copy()
        else:
            self.history_stream = self.history_data.copy()

        return self.history_stream

    @staticmethod
    def compute_features(df):
        """计算滑动窗口特征

        【知识点】特征工程 (Feature Engineering)
        原始数据往往不足以让模型学到有效模式。特征工程就是从原始数据中
        构造更有信息量的特征，帮助模型更好地学习。

        【知识点】滑动窗口统计特征
        对于时间序列数据，单个点的值意义有限，我们更关心"最近一段时间"的趋势：
        - rolling_mean: 滚动均值，反映近期平均水平，平滑噪声
        - rolling_std:  滚动标准差，反映近期波动程度
          波动突然变大可能意味着异常
        - 不同窗口大小(5 vs 15)捕捉不同时间尺度的趋势：
          短窗口(5)对变化更敏感，长窗口(15)更平滑稳定

        举例: 假设最近 5 个 CPU 值为 [28, 31, 30, 29, 95]
        - rolling_mean_5 = 42.6 (被异常值拉高)
        - rolling_std_5  = 24.8 (波动巨大)
        这两个特征能帮助模型识别"虽然当前值正常，但近期有异常波动"的模式

        【知识点】fillna(0) 的原因
        rolling(5).std() 在数据不足 5 个点时返回 NaN（无法计算标准差）。
        sklearn 的 IsolationForest 不接受 NaN 输入，所以用 0 填充。
        0 的含义: "数据不足时，认为没有波动"，这是合理的默认假设。
        """
        cpu = df["cpu"]
        features = pd.DataFrame({
            "cpu": cpu,
            "cpu_rolling_mean_5": cpu.rolling(window=5, min_periods=1).mean(),
            "cpu_rolling_std_5": cpu.rolling(window=5, min_periods=1).std().fillna(0),
            "cpu_rolling_mean_15": cpu.rolling(window=15, min_periods=1).mean(),
        })
        return features


# %%
# ============================================================================
# 3. 模拟 Airflow: 调度流水线 (Orchestration Pipeline)
# ============================================================================
#
# 【知识点】什么是 Airflow？
# Apache Airflow 是工作流调度平台，核心概念：
#   - DAG (有向无环图): 定义任务之间的依赖关系和执行顺序
#   - Task: DAG 中的一个具体步骤
#   - Scheduler: 按照 DAG 定义自动调度任务执行
#   - Operator: 任务的类型，如 PythonOperator、BashOperator
#
# 本脚本中的 run_dag() 方法就是一个简化的 DAG：
#   Task 1   → 数据采集 + 特征工程
#   Task 1.5 → 模型监控（用新数据测试旧模型）
#   Task 2   → 模型训练
#   Task 3   → 性能评估
#   Task 3.5 → 模型退化检测
#   Task 4   → 实验记录 + 模型注册
# ============================================================================
class MiniAirflowPipeline:
    """模拟 Airflow 的 DAG 任务流，负责自动化执行训练全过程"""

    def __init__(self, prometheus_source, mlflow_tracker):
        # 依赖注入: 将 Prometheus 和 MLflow 实例传入
        # 这种设计让组件之间松耦合，便于替换（如换成真实的 Prometheus 客户端）
        self.prometheus = prometheus_source
        self.mlflow = mlflow_tracker
        self.version_counter = 0

    def run_dag(self):
        """执行一次完整的训练流水线 (DAG)

        每次调用代表一次自动化的训练周期，类似 Airflow 的定时调度。
        """
        self.version_counter += 1
        print(f"\n--- [Airflow] Starting Pipeline Run #{self.version_counter} ---")

        # ---- Task 1: 数据采集 + 特征工程 ----
        # fetch_new_metrics: 从 Prometheus 拉取最新数据
        # compute_features: 对原始数据做特征工程
        data = self.prometheus.fetch_new_metrics()
        features = self.prometheus.compute_features(data)
        X = features.values

        # 【知识点】Ground Truth（真实标签）
        # 在无监督异常检测中，训练时不需要标签。但为了评估模型效果，
        # 我们需要一个"标准答案"来对比。这里用简单规则生成：
        # CPU > 80% → 标记为异常(-1)，否则标记为正常(1)
        # 实际生产中，标签来源于人工标注或历史事件记录
        true_labels = np.where(data["cpu"].values > 80, -1, 1)

        # ---- Task 1.5: 模型监控 - 用新数据测试旧模型 ----
        # 【知识点】模型监控 (Model Monitoring)
        # 模型部署后不是一劳永逸的。数据分布会随时间变化（概念漂移），
        # 导致模型效果逐渐下降。模型监控就是持续检测模型是否仍然有效。
        #
        # 这里用"旧模型在新数据上的表现"作为监控信号：
        # 如果旧模型在新数据上 accuracy 下降，说明数据分布可能已变化
        prev_model = self.mlflow.get_latest_model()
        prev_metrics = None
        if prev_model is not None:
            prev_predictions = prev_model.predict(X)
            prev_acc = accuracy_score(true_labels, prev_predictions)
            prev_metrics = {"accuracy": prev_acc}
            print(f" [Monitor] Previous model accuracy on new data: {prev_acc:.2%}")

        # ---- Task 2: 模型训练 ----
        # 【知识点】Isolation Forest（孤立森林）
        # 一种无监督异常检测算法，核心思想：
        #   "异常点少且不同，因此更容易被孤立（分离）"
        #
        # 工作原理：
        # 1. 随机选择一个特征
        # 2. 随机选择该特征的一个分割值
        # 3. 递归分割，直到每个数据点都被孤立（落在自己的叶节点）
        # 4. 异常点需要的分割次数更少（路径更短），因为它们远离大多数数据
        #
        # 关键参数：
        # - contamination: 预估数据中异常点的比例（0.05 = 5%）
        #   这个值影响模型的阈值：设高了会误报，设低了会漏报
        # - n_estimators: 集成中树的数量（100棵），越多越稳定但越慢
        params = {"contamination": 0.05, "n_estimators": 100}
        # params = {"contamination": 0.02, "n_estimators": 100}
        model = IsolationForest(**params, random_state=42)
        model.fit(X)

        # ---- Task 3: 性能评估 ----
        # 【知识点】评估指标详解
        # IsolationForest 的 predict 输出: 1=正常, -1=异常
        #
        # accuracy: (TP+TN) / 总数 — 整体正确率
        #   缺点: 在不平衡数据上误导（99%正常+1%异常，全猜正常也有99%准确率）
        #
        # precision (精确率): TP / (TP+FP) — 预测为异常的点中，真正异常的比例
        #   "我报警的里面，有多少是真问题？" — 精确率低 = 误报多
        #
        # recall (召回率): TP / (TP+FN) — 真正异常的点中，被检测出来的比例
        #   "真正的问题里，我抓住了多少？" — 召回率低 = 漏报多
        #
        # f1: precision 和 recall 的调和平均 — 综合指标
        #   适合不平衡数据场景，比 accuracy 更有参考价值
        #
        # pos_label=-1: 指定异常标签(-1)为正类，这样 precision/recall 针对异常检测计算
        # zero_division=0: 当某个指标分母为0时返回0而非报错
        predictions = model.predict(X)
        acc = accuracy_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions, pos_label=-1, zero_division=0)
        recall = recall_score(true_labels, predictions, pos_label=-1, zero_division=0)
        f1 = f1_score(true_labels, predictions, pos_label=-1, zero_division=0)

        ml_metrics = {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}
        print(f" [Eval] acc={acc:.2%} precision={precision:.2%} recall={recall:.2%} f1={f1:.2%}")

        # ---- Task 3.5: 模型退化检测 ----
        # 【知识点】模型退化 (Model Degradation) 与 回滚 (Rollback)
        # 对比新旧模型在同一批数据上的表现：
        # - 如果新模型明显更差（accuracy 下降超过 5%），说明训练可能出了问题
        # - 此时应该回滚到旧版本，而不是部署一个更差的模型
        # - 阈值 5% 是经验值，实际需要根据业务容忍度调整
        if prev_metrics is not None:
            acc_delta = acc - prev_metrics["accuracy"]
            if acc_delta < -0.05:
                print(f" [Monitor] Model degradation detected! Acc dropped by {abs(acc_delta):.2%}")
                print(f" [Monitor] Consider rolling back to version {self.version_counter - 1}")
            else:
                print(f" [Monitor] Model stable or improved (delta={acc_delta:+.2%})")

        # ---- Task 4: 实验记录 + 模型注册 ----
        # 将本次训练的所有信息持久化，确保实验可追溯、模型可回滚
        self.mlflow.log_experiment(self.version_counter, ml_metrics, params)
        self.mlflow.save_model(self.version_counter, model)

        print(f"--- [Airflow] Pipeline Run #{self.version_counter} Completed ---")


# %%
# ============================================================================
# 4. 主程序：模拟生产环境的持续运行 (Continuous Training Loop)
# ============================================================================
#
# 【知识点】持续训练 (Continuous Training, CT)
# CT 是 MLOps 的核心实践之一。与传统"训练一次，长期使用"不同，
# CT 的理念是：模型应该随数据的变化而持续更新。
#
# 典型触发条件：
# - 定时触发: 每天凌晨用最新数据重训（本脚本的模拟方式）
# - 数据驱动: 新数据量超过阈值时触发
# - 性能驱动: 监控发现模型效果下降时触发
# ============================================================================
if __name__ == "__main__":
    # 初始化三个核心组件
    mlflow = MiniMLflow()
    prom = MockPrometheus()
    airflow = MiniAirflowPipeline(prom, mlflow)

    print("Starting MLOps Continuous Training Simulation...")

    # 模拟 5 个调度周期（如 5 天的每日自动训练）
    for epoch in range(1, 6):
        # 执行一次完整的训练流水线
        airflow.run_dag()

        # 【知识点】在线推理 (Online Inference)
        # 训练完成后，立即用最新模型对最近的数据做检测。
        # 这模拟了生产环境中"模型更新后自动部署到推理服务"的流程。
        latest_model = mlflow.get_latest_model()
        if latest_model is not None:
            # 取最近 10 个数据点做实时检测
            recent_data = prom.history_data.tail(10)
            # 推理时也需要做同样的特征工程（训练和推理的特征必须一致！）
            recent_features = MockPrometheus.compute_features(recent_data)
            predictions = latest_model.predict(recent_features.values)
            # predict 返回 -1 表示异常，1 表示正常
            num_anomalies = np.count_nonzero(predictions == -1)
            print(
                f" [Inference] Real-time check: Found {num_anomalies} anomalies in recent window."
            )

    # ---- 最终汇总 ----
    print("\n" + "=" * 50)
    print("FINAL MLFLOW EXPERIMENT SUMMARY")
    print("=" * 50)
    for log in mlflow.experiment_logs:
        v = log["version"]
        ts = log["timestamp"].strftime("%H:%M:%S")
        m = log["metrics"]
        print(f"v{v} | {ts} | acc={m['accuracy']:.2%} prec={m['precision']:.2%} rec={m['recall']:.2%} f1={m['f1']:.2%}")

    # ---- 可视化 ----
    # 【知识点】数据可视化在 MLOps 中的重要性
    # 数字指标（accuracy、f1）只能反映整体趋势，无法展示数据的分布和模式。
    # 可视化能帮助我们发现：
    # - 异常是否聚集在某个时间段
    # - 数据分布是否发生了变化（概念漂移）
    # - 模型是否对某些类型的异常特别不敏感
    all_data = prom.history_data
    if len(all_data) > 0:
        plt.figure(figsize=(12, 5))
        plt.plot(range(len(all_data)), all_data["cpu"], color="steelblue", alpha=0.7, linewidth=0.8)
        anomaly_mask = all_data["cpu"] > 80
        anomaly_indices = all_data.index[anomaly_mask]
        plt.scatter(anomaly_indices, all_data.loc[anomaly_mask, "cpu"],
                    color="red", s=40, label="Anomaly (CPU > 80%)")
        plt.xlabel("Time Index")
        plt.ylabel("CPU Usage (%)")
        plt.title("Mini MLOps - CPU Time Series with Anomalies")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    # 清理临时模型文件
    for f in glob.glob("model_v*.pkl"):
        os.remove(f)
    print("\n[System] Cleanup complete. All temporary models deleted.")

# %%
# ==================================================
# FINAL MLFLOW EXPERIMENT SUMMARY
# ==================================================
# v1 | 20:42:46 | acc=96.00% prec=33.33% rec=100.00% f1=50.00%
# v2 | 20:42:47 | acc=97.00% prec=40.00% rec=100.00% f1=57.14%
# v3 | 20:42:47 | acc=96.67% prec=37.50% rec=100.00% f1=54.55%
# v4 | 20:42:47 | acc=96.50% prec=30.00% rec=100.00% f1=46.15%
# v5 | 20:42:47 | acc=96.00% prec=23.08% rec=100.00% f1=37.50%