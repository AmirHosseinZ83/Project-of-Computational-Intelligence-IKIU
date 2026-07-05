import os
import requests
import pandas as pd

project_root = os.path.dirname(os.path.abspath(__file__))
v3_path = os.path.join(project_root, "data", "v3", "churn_v3.csv")

df = pd.read_csv(v3_path)
sample = df.drop(columns=["ChurnValue"]).head(3)

payload = {"dataframe_split": sample.to_dict(orient="split")}

url = "http://127.0.0.1:5001/invocations"
response = requests.post(url, json=payload)

print(f"Status code: {response.status_code}")
print("Predictions:", response.json())
