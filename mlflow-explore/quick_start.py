#%%
# https://mlflow.org.cn/docs/latest/ml/getting-started/quickstart/
# !pip install mlflow chardet

# %%
import mlflow
mlflow.set_experiment("quick_start")

# %%
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

X, y = datasets.load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

params = {
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": 8888,
}
# %%
mlflow.sklearn.autolog()
lr = LogisticRegression(**params)
lr.fit(X_train, y_train)
# %%
# !mlflow server --port 5000
# %%
with mlflow.start_run():
    mlflow.log_params(params)
    lr = LogisticRegression(**params)
    lr.fit(X_train, y_train)
    model_info = mlflow.sklearn.log_model(sk_model=lr, name="iris_model")
    y_pred = lr.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.set_tag("training info", "basic LR model for iris dataset")
    
# %%
loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)
predictions = loaded_model.predict(X_test)
iris_feature_names = datasets.load_iris().feature_names
result = pd.DataFrame(X_test, columns=iris_feature_names)
result["predictions"] = predictions
result["actual_class"] = y_test
result[:4]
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
