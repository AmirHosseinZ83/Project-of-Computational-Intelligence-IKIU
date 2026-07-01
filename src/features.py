import pandas as pd
import numpy as np
import os
import sys
from sklearn.preprocessing import StandardScaler

def engineer_features(df: pd.DataFrame, save_path: str) -> pd.DataFrame:

    df_fe = df.copy()
    
    # 1. Create a new feature: Total charges per month ratio
    if 'MonthlyCharges' in df_fe.columns and 'TotalCharges' in df_fe.columns:
        df_fe['ChargesRatio'] = df_fe['TotalCharges'] / (df_fe['MonthlyCharges'] + 1e-5)

    # 2. Define standard numerical columns after spaces are removed
    # In Telco dataset, these are the continuous numeric variables
    num_cols = [
        'TenureMonths', 'MonthlyCharges', 'TotalCharges', 
        'ChargesRatio', 'ChurnScore', 'CLTV'
    ]
    
    # Filter only existing numerical columns
    num_cols = [col for col in num_cols if col in df_fe.columns]
    
    # 3. Apply StandardScaler
    if num_cols:
        scaler = StandardScaler()
        df_fe[num_cols] = scaler.fit_transform(df_fe[num_cols])
        print(f" Successfully scaled continuous features: {num_cols}")

    # Save the final engineered data as version v3 (CSV)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_fe.to_csv(save_path, index=False)
    
    print(f"Feature engineering complete. Saved to {save_path}. Shape: {df_fe.shape}")
    return df_fe

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    
    if project_root not in sys.path:
        sys.path.append(project_root)
        
    v2_path = os.path.join(project_root, "data", "v2", "churn_v2.csv")
    v3_path = os.path.join(project_root, "data", "v3", "churn_v3.csv")
    
    try:
        if not os.path.exists(v2_path):
            raise FileNotFoundError("Missing v2 data! Run preprocessing.py first.")
            
        v2_df = pd.read_csv(v2_path)
        v3_df = engineer_features(v2_df, v3_path)
        print("\n--- First 2 rows of engineered data (v3) ---")
        print(v3_df.head(2))
    except Exception as e:
        print(f"An error occurred during feature engineering: {e}")