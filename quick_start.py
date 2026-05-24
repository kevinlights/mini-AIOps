#%%
# !pip install matplotlib scikit-learn
#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# 1. 模拟数据生成 (Simulating K8s Metrics)
# ==========================================
def generate_k8s_data():
    np.random.seed(42)
    n_samples = 500
    
    # 生成“正常”的 CPU 使用率数据 (正态分布，均值 30%, 标准差 5%)
    normal_cpu = np.random.normal(30, 5, n_samples)
    
    # 生成“异常”的数据 (突然飙升到 80%-95%)
    n_outliers = 20
    outlier_cpu = np.random.uniform(80, 95, n_outliers)
    
    # 合并数据
    data = np.concatenate([normal_cpu, outlier_cpu])
    
    # 创建时间轴 (模拟连续的监控时间点)
    time = pd.date_range(start="2023-10-01", periods=len(data), freq='min')
    
    # 构造 DataFrame
    df = pd.DataFrame({'timestamp': time, 'cpu_usage': data})
    
    # 创建“真实标签”用于评估 (1 为正常, -1 为异常)
    # 注意：在实际生产中，我们是没有这个 true_labels 的，这是为了演示训练效果
    labels = np.array([1] * n_samples + [-1] * n_outliers)
    
    return df, labels

df, true_labels = generate_k8s_data()

# df:
# 	timestamp	cpu_usage
# 0	2023-10-01 00:00:00	32.483571
# 1	2023-10-01 00:01:00	29.308678
# 2	2023-10-01 00:02:00	33.238443

# len(true_labels): 520
#%%
df.head(3)
#%%
# ==========================================
# 2. 模型训练 (Model Training - Unsupervised)
# ==========================================
# 我们只把数值传给模型，不告诉它谁是异常（这就是无监督学习）
X = df[['cpu_usage']].values

# 初始化孤立森林算法
# contamination 参数：预估数据中异常点的比例（非常关键！）
model = IsolationForest(contamination=0.04, random_state=42)

# 开始训练
model.fit(X)

# 进行预测
# 预测结果：1 代表正常，-1 代表异常
df['anomaly_prediction'] = model.predict(X)

# 	timestamp	cpu_usage	anomaly_prediction
# 0	2023-10-01 00:00:00	32.483571	1
# 1	2023-10-01 00:01:00	29.308678	1
# 2	2023-10-01 00:02:00	33.238443	1

#%%
df.head(3)

#%%
# ==========================================
# 3. 模型评估 (Model Evaluation)
# ==========================================
# 将预测值与我们预设的真实标签进行对比
report = classification_report(true_labels, df['anomaly_prediction'], target_names=['Anomaly', 'Normal'])
conf_matrix = confusion_matrix(true_labels, df['anomaly_prediction'])

print("--- 评估报告 ---")
print(report)
print("--- 混淆矩阵 (Confusion Matrix) ---")
# 在 sklearn 的混淆矩阵中，类别是按从小到大排序的。由于你的标签是 [-1, 1]：
# 索引 0 代表的是 Anomaly (-1)
# 索引 1 代表的是 Normal (1)
print(f"实际异常 (-1):  {conf_matrix[0,0]} (预测为异常)  {conf_matrix[0,1]} (预测为正常)")
print(f"实际正常 (1):   {conf_matrix[1,0]} (预测为异常)  {conf_matrix[1,1]} (预测为正常)")

# --- 评估报告 ---
#               precision    recall  f1-score   support

#      Anomaly       0.76      0.80      0.78        20
#       Normal       0.99      0.99      0.99       500

#     accuracy                           0.98       520
#    macro avg       0.88      0.90      0.89       520
# weighted avg       0.98      0.98      0.98       520

# --- 混淆矩阵 (Confusion Matrix) ---
# 实际异常 (-1):  16 (预测为异常)  4 (预测为正常)
# 实际正常 (1):   5 (预测为异常)  495 (预测为正常)
#%%
# ==========================================
# 4. 可视化 (Visualization)
# ==========================================
plt.figure(figsize=(12, 6))
plt.plot(df['timestamp'], df['cpu_usage'], color='blue', label='CPU Usage (%)', alpha=0.6)

# 找出被预测为异常的点并标红
anomalies = df[df['anomaly_prediction'] == -1]
plt.scatter(anomalies['timestamp'], anomalies['cpu_usage'], color='red', label='Detected Anomaly', s=50)

plt.title("K8s Service CPU Usage Anomaly Detection (Isolation Forest)")
plt.xlabel("Time")
plt.ylabel("CPU Usage (%)")
plt.legend()
plt.grid(True)
plt.show()

# %%
