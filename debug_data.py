# debug_data.py
import pandas as pd

def debug_datasets():
    """Debug the batch ID matching issue"""
    
    print("="*60)
    print("DEBUGGING BATCH ID MISMATCH")
    print("="*60)
    
    # Load both datasets
    process_df = pd.read_excel('_h_batch_process_data.xlsx')
    production_df = pd.read_excel('_h_batch_production_data.xlsx')
    
    print("\n📊 PROCESS DATA:")
    print(f"Shape: {process_df.shape}")
    print(f"Unique Batch IDs: {sorted(process_df['Batch_ID'].unique())}")
    print(f"Number of unique batches: {process_df['Batch_ID'].nunique()}")
    
    print("\n📈 PRODUCTION DATA:")
    print(f"Shape: {production_df.shape}")
    print(f"Unique Batch IDs: {sorted(production_df['Batch_ID'].unique())}")
    print(f"Number of unique batches: {production_df['Batch_ID'].nunique()}")
    
    # Find common batches
    process_batches = set(process_df['Batch_ID'].unique())
    production_batches = set(production_df['Batch_ID'].unique())
    
    common = process_batches & production_batches
    only_process = process_batches - production_batches
    only_production = production_batches - process_batches
    
    print("\n🔄 BATCH ID COMPARISON:")
    print(f"Common batches: {sorted(common)}")
    print(f"Only in process: {sorted(only_process)}")
    print(f"Only in production: {sorted(only_production)}")
    
    # Check for formatting issues
    print("\n🔍 CHECKING FORMATTING ISSUES:")
    
    # Check if there are any batches that match after stripping
    process_stripped = {str(b).strip() for b in process_batches}
    production_stripped = {str(b).strip() for b in production_batches}
    
    common_stripped = process_stripped & production_stripped
    print(f"Common after stripping: {sorted(common_stripped)}")
    
    # Check if there are any batches that match after converting to uppercase
    process_upper = {str(b).upper().strip() for b in process_batches}
    production_upper = {str(b).upper().strip() for b in production_batches}
    
    common_upper = process_upper & production_upper
    print(f"Common after uppercase: {sorted(common_upper)}")

if __name__ == "__main__":
    debug_datasets()