# src/data_loader.py
import pandas as pd
import os

def load_raw_data(file_path: str) -> pd.DataFrame:
    """
    Load the raw dataset from the given file path.
    Supports both CSV and Excel (.xlsx) formats.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: File not found at {file_path}")
        
    if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        df = pd.read_excel(file_path, engine='openpyxl')
    else:
        df = pd.read_csv(file_path)
        
    print(f"✅ Data loaded successfully. Shape: {df.shape}")
    return df

if __name__ == "__main__":
    # Get the absolute path of the directory where this script lives (src/)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Go up one level to the project root directory
    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    
    # Define the exact path to your file (update the filename if yours is different!)
    # Put your exact file name here instead of 'Telco-Customer-Churn.xlsx' if it differs
    file_name = "Telco_customer_churn.xlsx" 
    path = os.path.join(project_root, "data", "v1", file_name)
    
    print(f"Attempting to load file from: {path}")
    
    try:
        data = load_raw_data(path)
        print("\n--- First 5 rows of raw data ---")
        print(data.head(2))
    except Exception as e:
        print(f"An error occurred: {e}")