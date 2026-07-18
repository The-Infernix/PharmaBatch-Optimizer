# check_data.py
import pandas as pd

def inspect_excel_files():
    """Inspect the Excel files to understand their structure"""
    
    print("="*60)
    print("INSPECTING EXCEL FILES")
    print("="*60)
    
    # Check process data
    try:
        process_df = pd.read_excel('_h_batch_process_data.xlsx')
        print("\n📊 PROCESS DATA:")
        print(f"Shape: {process_df.shape}")
        print(f"Columns: {process_df.columns.tolist()}")
        print("\nFirst 5 rows:")
        print(process_df.head())
        print("\nData types:")
        print(process_df.dtypes)
    except Exception as e:
        print(f"Error reading process data: {e}")
    
    # Check production data
    try:
        production_df = pd.read_excel('_h_batch_production_data.xlsx')
        print("\n" + "="*60)
        print("📈 PRODUCTION DATA:")
        print(f"Shape: {production_df.shape}")
        print(f"Columns: {production_df.columns.tolist()}")
        print("\nFirst 5 rows:")
        print(production_df.head())
        print("\nData types:")
        print(production_df.dtypes)
    except Exception as e:
        print(f"Error reading production data: {e}")

if __name__ == "__main__":
    inspect_excel_files()