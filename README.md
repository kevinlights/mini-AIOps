# Mini AIOPS

## Project Overview
这个项目通过一个循环（模拟 Airflow 的调度），演示以下企业级核心逻辑：
1. Data Ingestion (数据采集)：模拟从 Prometheus 抓取实时指标。 
2. Feature Engineering (特征工程)：计算滑动窗口特征。 
3. Model Versioning (模型版本管理)：使用类似 MLflow 的逻辑，记录每一次训练的参数、指标和模型文件。 
4. Continuous Training (持续训练)：随着新数据的进入，不断更新模型权重。 
5. Model Monitoring (模型监控)：对比新旧模型的表现，判断是否需要触发重新部署。

