# === 文件概览 / File Overview ===
# 这个文件的主要功能是使用 MLflow 记录机器学习实验的完整流程（自动记录 + 手动记录）
# This file demonstrates the complete MLflow experiment logging workflow (autolog + manual logging)
#
# 核心流程 / Core Workflow:
# 1. 设置 MLflow 实验 / Set up MLflow experiment
# 2. 加载鸢尾花数据集并分割 / Load and split iris dataset
# 3. autolog 方式训练模型 / Train model with autolog
# 4. 手动记录方式训练模型 / Train model with manual logging
# 5. 加载已保存的模型并预测 / Load saved model and predict
#
# 关键概念 / Key Concepts:
# - MLflow: 实验管理工具，可以记录模型的参数、指标和产物，就像实验笔记本
# - Logistic Regression: 逻辑回归，一种分类算法，虽然名字里有"回归"，但其实是用来做分类的
# - autolog vs 手动记录: autolog 一行代码自动记录一切，手动记录更灵活可控
# - Model URI: 模型的唯一地址，通过它可以加载之前保存的模型
#
# 参考文档 / Reference: https://mlflow.org.cn/docs/latest/ml/getting-started/quickstart/

#%%
# https://mlflow.org.cn/docs/latest/ml/getting-started/quickstart/
# !pip install mlflow chardet

# %%
# === 第一部分：设置实验 / Part 1: Set Up Experiment ===
# 创建/切换到一个命名的实验，类似于在笔记本中翻开一页新的实验记录
# Create/switch to a named experiment, like opening a new page in a lab notebook

import mlflow
mlflow.set_experiment("quick_start")  # 实验名称，所有 Run 都会归到这个实验下面

# %%
# === 第二部分：数据准备 / Part 2: Data Preparation ===
# 加载鸢尾花数据集并分割为训练集和测试集，就像准备食材一样
# Load iris dataset and split into train/test sets, like preparing ingredients

import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

X, y = datasets.load_iris(return_X_y=True)  # X: 4个特征(花萼/花瓣的长宽), y: 3个品种(0/1/2)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)  # 80%训练, 20%测试; random_state保证可复现

params = {
    "solver": "lbfgs",        # 优化算法: lbfgs 是拟牛顿法，适合小数据集
    "max_iter": 1000,         # 最大迭代次数: 允许算法最多跑1000轮来寻找最优解
    "random_state": 8888,     # 随机种子: 保证结果可复现，换一个数字结果可能不同
}
# %%
# === 第三部分：autolog 自动记录 / Part 3: Autolog ===
# autolog 是 MLflow 的"一键记录"功能，只需一行代码就能自动记录参数、指标、模型等
# autolog is MLflow's "one-click logging" feature — one line auto-logs params, metrics, model, etc.
# 注意: autolog 会在 .fit() 时自动创建一个 Run，无需手动 start_run
# Note: autolog auto-creates a Run on .fit(), no manual start_run needed

mlflow.sklearn.autolog()  # 开启 sklearn 的自动记录，之后所有 sklearn 模型的训练都会被自动追踪
lr = LogisticRegression(**params)
lr.fit(X_train, y_train)  # 训练模型，autolog 会自动记录参数、指标、模型产物
# %%
# !mlflow server --port 5000  # 启动 MLflow UI 服务器，在浏览器中查看实验记录
                               # Start MLflow UI server to view experiment records in browser

# === 第四部分：手动记录训练 / Part 4: Manual Logging ===
# 使用 mlflow.start_run() 开启一次实验记录，手动控制记录哪些内容
# Use mlflow.start_run() to start a run with manual control over what to log
# 与 autolog 的区别: 手动记录更灵活，可以选择性记录；autolog 记录一切但不够精细
# Difference from autolog: manual logging is more flexible; autolog logs everything but less fine-grained

with mlflow.start_run():                     # 开启一个 Run（一次实验记录），with 保证即使出错也能正确关闭
    mlflow.log_params(params)                # 记录超参数: solver, max_iter, random_state
    lr = LogisticRegression(**params)
    lr.fit(X_train, y_train)                 # 训练: 让模型从训练数据中学习规律，就像学生做练习题
    model_info = mlflow.sklearn.log_model(sk_model=lr, name="iris_model")  # 保存训练好的模型，返回 model_info 包含 model_uri
    y_pred = lr.predict(X_test)              # 预测: 用学到的规律对测试数据做判断，就像参加考试
    accuracy = accuracy_score(y_test, y_pred)  # 计算准确率: 预测对了多少，1.0满分，0.5相当于瞎猜
    mlflow.log_metric("accuracy", accuracy)  # 记录指标: 把准确率写入实验记录
    mlflow.set_tag("training info", "basic LR model for iris dataset")  # 添加标签: 方便在 UI 中筛选和识别
    
# %%
# === 第五部分：加载模型并预测 / Part 5: Load Model & Predict ===
# 通过 model_uri 加载之前保存的模型，无需重新训练即可使用
# Load previously saved model via model_uri, no need to retrain

loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)  # 使用 pyfunc 加载，pyfunc 是通用格式，不依赖 sklearn
predictions = loaded_model.predict(X_test)  # 用加载的模型做预测
iris_feature_names = datasets.load_iris().feature_names  # 获取特征名称，用于结果展示
result = pd.DataFrame(X_test, columns=iris_feature_names)
result["predictions"] = predictions   # 模型预测的品种
result["actual_class"] = y_test       # 真实的品种，与 predictions 对比可知模型是否预测正确
result[:4]
# 输出字段说明 / Output Field Explanation:
# sepal length (cm): 花萼长度 / sepal length
# sepal width (cm):  花萼宽度 / sepal width
# petal length (cm): 花瓣长度 / petal length
# petal width (cm):  花瓣宽度 / petal width
# predictions:       模型预测的品种 (0=Setosa, 1=Versicolor, 2=Virginica)
# actual_class:      真实的品种，与 predictions 对比可知模型是否预测正确
# sepal length (cm)	sepal width (cm)	petal length (cm)	petal width (cm)	predictions	actual_class
# 0	6.1	2.8	4.7	1.2	1	1
# 1	5.7	3.8	1.7	0.3	0	0
# 2	7.7	2.6	6.9	2.3	2	2
# 3	6.0	2.9	4.5	1.5	1	1
# %%
iris_feature_names
# ['sepal length (cm)',
#  'sepal width (cm)',
#  'petal length (cm)',
#  'petal width (cm)']
# %%

# === 核心原理 / Core Principle ===
# 整个文件的核心原理是：用数据训练模型 → 用模型做预测 → 记录实验结果
# The core principle: train model with data → predict with model → log experiment results
#
# 这就像一个学生的学习过程 / Like a student's learning process:
# 1. 训练 = 做练习题 (X_train, y_train) — 学生通过练习学习规律
# 2. 预测 = 参加考试 (X_test → predictions) — 学生用学到的知识答题
# 3. 评估 = 对答案看分数 (accuracy_score) — 老师批改试卷
# 4. 记录 = 把成绩写在成绩单上 (mlflow.log_metric) — 存档备查
#
# MLflow 的两种记录方式对比 / MLflow Logging Comparison:
# ┌─────────────┬──────────────────────────┬──────────────────────────┐
# │             │ autolog 自动记录          │ manual 手动记录           │
# ├─────────────┼──────────────────────────┼──────────────────────────┤
# │ 代码量       │ 1行 (mlflow.sklearn.autolog) │ 多行 (start_run + log_*) │
# │ 灵活性       │ 低，自动记录一切           │ 高，选择性记录            │
# │ 适用场景     │ 快速实验、探索性分析        │ 生产环境、精细控制         │
# │ Run 管理     │ 自动创建                  │ 手动 start_run()         │
# └─────────────┴──────────────────────────┴──────────────────────────┘
#
# 进一步学习 / Further Learning:
# - MLflow Model Registry: 模型注册表，管理模型的生命周期 (Staging → Production)
# - MLflow Projects: 将实验打包成可重复运行的项目
# - MLflow Models: 统一的模型打包格式，支持部署到多种环境 (Docker, SageMaker, etc.)
