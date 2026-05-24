# %%
import numpy as np
import pandas as pd
import datetime
import os
import pickle
import glob
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score


# ==========================================
# 1. 模拟 MLflow: 模型仓库与实验追踪 (Experiment Tracking)
# ==========================================
class MiniMLflow:
    """模拟 MLflow 的实验管理功能"""

    def __init__(self):
        self.experiment_logs = []
        self.model_registry = {}  # 存储版本化的模型文件

    def log_experiment(self, version, metrics, params):
        """记录实验参数和指标"""
        log_entry = {
            "version": version,
            "timestamp": datetime.datetime.now(),
            "metrics": metrics,
            "params": params,
        }
        self.experiment_logs.append(log_entry)
        print(f" [MLflow] Logged Version {version}: Metrics={metrics}")

    def save_model(self, version, model):
        """保存模型到‘注册表’"""
        filename = f"model_v{version}.pkl"
        with open(filename, "wb") as f:
            pickle.dump(model, f)
        self.model_registry[version] = filename
        print(f" [MLflow] Model v{version} saved to {filename}")

    def get_latest_model(self):
        """获取最新版本的模型进行推理"""
        if not self.model_registry:
            return None
        latest_v = max(self.model_registry.keys())
        with open(self.model_registry[latest_v], "rb") as f:
            return pickle.load(f)


# %%
# ==========================================
# 2. 模拟 Prometheus: 数据源 (Data Source)
# ==========================================
class MockPrometheus:
    """模拟 Prometheus 数据库，持续产生带时间戳的监控指标"""

    def __init__(self):
        self.history_data = pd.DataFrame(columns=["ts", "cpu"])

    def fetch_new_metrics(self, batch_size=50):
        """抓取一批新的 CPU 使用率数据，并模拟异常注入"""
        start_time = datetime.datetime.now()

        # 正确的写法：使用 pd.Timedelta 生成递增的时间序列
        new_timestamps = [
            start_int + pd.Timedelta(minutes=i)
            for i, start_int in enumerate([start_time] * batch_size)
        ]

        # 生成正常数据 (均值 30%, 标准差 5%)
        new_values = np.random.normal(30, 5, batch_size)

        # 模拟异常注入：有 30% 的概率在当前批次中产生一个 CPU 飙升点
        if np.random.rand() > 0.7:
            anomaly_idx = np.random.randint(0, batch_size)
            new_values[anomaly_idx] = 95.0
            print(
                f" [Prometheus] !!! Alert: Anomaly injected at index {anomaly_idx} !!!"
            )

        new_batch = pd.DataFrame({"ts": new_timestamps, "cpu": new_values})
        self.history_data = pd.concat([self.history_data, new_batch], ignore_index=True)

        # 保持窗口大小，只保留最近的 300 条数据用于训练（模拟滑动窗口特征）
        if len(self.history_data) > 300:
            self.history_stream = self.history_data.tail(300).copy()
        else:
            self.history_stream = self.history_data.copy()

        return self.history_stream


# %%
# ==========================================
# 3. 模拟 Airflow: 调度流水线 (Orchestration Pipeline)
# ==========================================
class MiniAirflowPipeline:
    """模拟 Airflow 的 DAG 任务流，负责自动化执行训练全过程"""

    def __init__(self, prometheus_source, mlflow_tracker):
        self.prometheus = prometheus_source
        self.mlflow = mlflow_tracker
        self.version_counter = 0

    def run_dag(self):
        """执行一次完整的训练流水线 (DAG)"""
        self.version_counter += 1
        print(f"\n--- [Airflow] Starting Pipeline Run #{self.version_counter} ---")

        # Task 1: 数据抓取与特征提取
        data = self.prometheus.fetch_new_metrics()
        X = data[["cpu"]].values

        # 为了评估，我们需要知道哪些是真正的异常（Ground Truth）
        # 在实际生产中，这是通过人工标注或规则确定的
        true_labels = np.where(data["cpu"].values > 80, -1, 1)

        # Task 2: 模型训练 (Isolation Forest)
        params = {"contamination": 0.05, "n_estimators": 100}
        model = IsolationForest(**params, random_state=42)
        model.fit(X)

        # Task 3: 性能评估
        predictions = model.predict(X)
        acc = accuracy_score(true_labels, predictions)

        # Task 4: MLflow 记录与模型注册
        self.mlint_metrics = {"accuracy": acc}
        self.mlflow.log_experiment(self.version_counter, self.mlint_metrics, params)
        self.mlflow.save_model(self.version_counter, model)

        print(f"--- [Airflow] Pipeline Run #{self.version_counter} Completed ---")


# %%
# ==========================================
# 4. 主程序：模拟生产环境的持续运行 (Continuous Training Loop)
# ==========================================
if __name__ == "__main__":
    # 初始化组件
    mlflow = MiniMLflow()
    prom = MockPrometheus()
    airflow = MiniAirflowPipeline(prom, mlflow)

    print("🚀 Starting MLOps Continuous Training Simulation...")

    # 模拟持续运行 5 个周期 (例如 5 天的自动调度任务)
    for epoch in range(1, 6):
        airflow.run_dag()

        # 模拟【推理阶段】：使用最新部署的模型进行实时监控检测
        latest_model = mlflow.get_latest_model()
        if latest_model is not None:
            # 获取当前最新的数据点进行即时检测
            current_data = prom.history_data.tail(10)[["cpu"]].values
            predictions = latest_model.predict(current_data)
            num_anomalies = np.count_nonzero(predictions == -1)
            print(
                f" [Inference] Real-time check: Found {num_anomalies} anomalies in recent window."
            )

    # --- 最终汇总展示 ---
    print("\n" + "=" * 40)
    print("📊 FINAL MLFLOW EXPERIMENT SUMMARY")
    print("=" * 40)
    for log in mlflow.experiment_logs:
        v = log["version"]
        ts = log["timestamp"].strftime("%H:%M:%S")
        acc = log["metrics"]["accuracy"]
        print(f"Version: v{v} | Time: {ts} | Accuracy: {acc:.2%}")

    # 清理本次演示产生的临时模型文件
    for f in glob.glob("model_v*.pkl"):
        os.remove(f)
    print("\n[System] Cleanup complete. All temporary models deleted.")

# %%
