# src/preprocessing.py
import pandas as pd
import numpy as np
import os
import sys

def clean_data(df: pd.DataFrame, save_path: str) -> pd.DataFrame:
    """
    Step 2: Clean the raw data (v2)
    - Fix TotalCharges object type issue
    - Handle missing values with median
    - Encode categorical variables to numerical values
    """
    df_clean = df.copy()
    
    # 1. Fix TotalCharges column (replace spaces with NaN and convert to float)
    if 'TotalCharges' in df_clean.columns:
        df_clean['TotalCharges'] = df_clean['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)
        df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'])
        
        # Fill missing values with the median of the column
        median_value = df_clean['TotalCharges'].median()
        df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(median_value)
        
    # 2. Drop unnecessary ID columns (like customerID)
    id_cols = [col for col in df_clean.columns if 'id' in col.lower()]
    if id_cols:
        df_clean = df_clean.drop(columns=id_cols)
        
    # 3. Standardize the target variable (Churn) to 0 and 1
    for churn_col in ['Churn', 'Churn Value', 'ChurnLabel', 'ChurnValue']:
        if churn_col in df_clean.columns:
            df_clean[churn_col] = df_clean[churn_col].map({'Yes': 1, 'No': 0, 'True': 1, 'False': 0, 1: 1, 0: 0})
            df_clean = df_clean.rename(columns={churn_col: 'ChurnValue'})
            break

    # 4. Convert text categories to numbers using One-Hot Encoding
    categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
    if categorical_cols:
        df_clean = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True)
    
    # Convert boolean columns to integers (1/0)
    bool_cols = df_clean.select_dtypes(include=['bool']).columns
    df_clean[bool_cols] = df_clean[bool_cols].astype(int)

    # Save the clean data as version v2 (CSV)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_clean.to_csv(save_path, index=False)
    
    print(f"✅ Data cleaned and saved to {save_path}. New Shape: {df_clean.shape}")
    return df_clean

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    
    # Add project root to sys.path to allow running this script directly
    if project_root not in sys.path:
        sys.path.append(project_root)
        
    from src.data_loader import load_raw_data
    
    # FIXED: Using the exact matching filename from your system (with underscores)
    raw_path = os.path.join(project_root, "data", "v1", "Telco_customer_churn.xlsx")
    save_path = os.path.join(project_root, "data", "v2", "churn_v2.csv")
    
    try:
        raw_df = load_raw_data(raw_path)
        clean_df = clean_data(raw_df, save_path)
        print("\n--- First 2 rows of clean data (v2) ---")
        print(clean_df.head(2))
    except Exception as e:
        print(f"An error occurred during cleaning: {e}")