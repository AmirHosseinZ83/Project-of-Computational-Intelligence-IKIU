# src/feature_engineering.py
import pandas as pd
import numpy as np
import os
import sys
from sklearn.preprocessing import StandardScaler

def engineer_features(df: pd.DataFrame, save_path: str) -> pd.DataFrame:
    """
    Step 3: Feature Engineering (v3)
    - Create new interaction features
    - Scale numerical features using StandardScaler
    """
    df_fe = df.copy()
    
    # 1. Create a new feature: Total charges per month ratio
    if 'MonthlyCharges' in df_fe.columns and 'TotalCharges' in df_fe.columns:
        # Avoid division by zero by adding a tiny epsilon (1e-5)
        df_fe['ChargesRatio'] = df_fe['TotalCharges'] / (df_fe['MonthlyCharges'] + 1e-5)

    # 2. Define numerical columns that need scaling
    num_cols = [col for col in ['tenure', 'Tenure', 'MonthlyCharges', 'TotalCharges', 'ChargesRatio'] if col in df_fe.columns]
    
    # 3. Apply StandardScaler (Mean = 0, Variance = 1)
    if num_cols:
        scaler = StandardScaler()
        df_fe[num_cols] = scaler.fit_transform(df_fe[num_cols])
        print(f"🔹 Scaled continuous features: {num_cols}")

    # Save the final engineered data as version v3 (CSV)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_fe.to_csv(save_path, index=False)
    
    print(f"✅ Feature engineering complete. Saved to {save_path}. Shape: {df_fe.shape}")
    return df_fe

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    
    if project_root not in sys.path:
        sys.path.append(project_root)
        
    # Load data from v2 and save engineered data to v3
    v2_path = os.path.join(project_root, "data", "v2", "churn_v2.csv")
    v3_path = os.path.join(project_root, "data", "v3", "churn_v3.csv")
    
    try:
        if not os.path.exists(v2_path):
            raise FileNotFoundError(f"Missing v2 data! Run preprocessing.py first.")
            
        v2_df = pd.read_csv(v2_path)
        v3_df = engineer_features(v2_df, v3_path)
        print("\n--- First 2 rows of engineered data (v3) ---")
        print(v3_df.head(2))
    except Exception as e:
        print(f"An error occurred during feature engineering: {e}")