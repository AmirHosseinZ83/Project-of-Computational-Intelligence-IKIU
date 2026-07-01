import pandas as pd
import os

def load_raw_data(file_path: str) -> pd.DataFrame:

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: File not found at {file_path}")
        
    if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        df = pd.read_excel(file_path, engine='openpyxl')
    else:
        df = pd.read_csv(file_path)
        
    print(f" Data loaded successfully. Shape: {df.shape}")
    return df

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    
    file_name = "Telco_customer_churn.xlsx" 
    path = os.path.join(project_root, "data", "v1", file_name)
    
    print(f"Attempting to load file from: {path}")
    
    try:
        data = load_raw_data(path)
        print("\n--- First 5 rows of raw data ---")
        print(data.head(2))
    except Exception as e:
        print(f"An error occurred: {e}")