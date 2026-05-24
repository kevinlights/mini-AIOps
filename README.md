# Mini AIOPS

## Project Overview

### MLFlow 实现
这个项目通过一个循环（模拟 Airflow 的调度），演示以下企业级核心逻辑：
1. Data Ingestion (数据采集)：模拟从 Prometheus 抓取实时指标。 
2. Feature Engineering (特征工程)：计算滑动窗口特征。 
3. Model Versioning (模型版本管理)：使用类似 MLflow 的逻辑，记录每一次训练的参数、指标和模型文件。 
4. Continuous Training (持续训练)：随着新数据的进入，不断更新模型权重。 
5. Model Monitoring (模型监控)：对比新旧模型的表现，判断是否需要触发重新部署。

## LLM 集成
MLFlow 提供异常数据，让 LLM 模型分析并生成异常报告。
1. 模拟从 ELK 中获取日志信息
2. 模拟从 Prometheus 中获取指标数据
3. 从 MLFlow 中获取异常数据
4. 调用 LLM 模型，生成异常报告
