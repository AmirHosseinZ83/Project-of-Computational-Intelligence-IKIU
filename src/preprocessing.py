import pandas as pd
import numpy as np
import os
import sys

def clean_data(df: pd.DataFrame, save_path: str) -> pd.DataFrame:

    df_clean = df.copy()
    
    # 0. Standardize column names (Remove spaces to handle 'Total Charges' vs 'TotalCharges')
    df_clean.columns = df_clean.columns.str.replace(' ', '')
    print(f"Standardized column names. Examples: {list(df_clean.columns[:5])}")
    
    # 1. Fix TotalCharges column (Now guaranteed to have no space)
    if 'TotalCharges' in df_clean.columns:
        df_clean['TotalCharges'] = df_clean['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)
        df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
        
        # Fill missing values with the median
        median_value = df_clean['TotalCharges'].median()
        df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(median_value)
        print("Converted TotalCharges to numeric successfully.")
        
    # Also ensure MonthlyCharges and Tenure are numeric just in case
    for col in ['MonthlyCharges', 'TenureMonths', 'Tenure']:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    # 2. Drop unnecessary ID columns
    id_cols_to_drop = [col for col in df_clean.columns if 'id' in col.lower() or 'customer' in col.lower()]
    if id_cols_to_drop:
        df_clean = df_clean.drop(columns=id_cols_to_drop)
        print(f"[*] Dropped ID columns: {id_cols_to_drop}")
        
    # 3. Drop High-Cardinality and Data Leakage columns (Updated names without spaces)
    leakage_and_high_card = [
        'ChurnReason', 'ChurnLabel', 'City', 'ZipCode', 
        'Country', 'State', 'Count', 'Quarter', 'LatLong'
    ]
    cols_to_drop = [col for col in leakage_and_high_card if col in df_clean.columns]
    if cols_to_drop:
        df_clean = df_clean.drop(columns=cols_to_drop)
        print(f"[*] Dropped leakage/high-cardinality columns: {cols_to_drop}")
        
    # 4. Standardize the target variable (Churn) to 0 and 1
    for churn_col in ['Churn', 'ChurnValue', 'ChurnScore']:
        # We keep ChurnValue or Churn as main target, but make sure it's 1 and 0
        if churn_col == 'ChurnValue' and churn_col in df_clean.columns:
            df_clean['ChurnValue'] = df_clean['ChurnValue'].map({'Yes': 1, 'No': 0, 'True': 1, 'False': 0, 1: 1, 0: 0})
            
    # If ChurnValue doesn't exist but 'Churn' does:
    if 'ChurnValue' not in df_clean.columns and 'Churn' in df_clean.columns:
        df_clean['ChurnValue'] = df_clean['Churn'].map({'Yes': 1, 'No': 0, 'True': 1, 'False': 0, 1: 1, 0: 0})
        df_clean = df_clean.drop(columns=['Churn'])

    # 5. Convert text categories to numbers using One-Hot Encoding
    categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
    if categorical_cols:
        print(f"[*] Columns to One-Hot Encode: {categorical_cols}")
        df_clean = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True)
    
    # Convert boolean columns to integers (1/0)
    bool_cols = df_clean.select_dtypes(include=['bool']).columns
    df_clean[bool_cols] = df_clean[bool_cols].astype(int)

    # Save the clean data as version v2 (CSV)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_clean.to_csv(save_path, index=False)
    
    print(f" Data cleaned and saved to {save_path}. New Shape: {df_clean.shape}")
    return df_clean

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    
    if project_root not in sys.path:
        sys.path.append(project_root)
        
    from src.data_loader import load_raw_data
    
    raw_path = os.path.join(project_root, "data", "v1", "Telco_customer_churn.xlsx")
    save_path = os.path.join(project_root, "data", "v2", "churn_v2.csv")
    
    try:
        raw_df = load_raw_data(raw_path)
        clean_df = clean_data(raw_df, save_path)
        print("\n--- First 2 rows of clean data (v2) ---")
        print(clean_df.head(2))
    except Exception as e:
        print(f"An error occurred during cleaning: {e}")