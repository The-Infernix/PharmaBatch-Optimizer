# run.py
import streamlit as st
import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    packages = [
        'streamlit',
        'pandas',
        'numpy',
        'scikit-learn',
        'xgboost',
        'plotly',
        'joblib',
        'scipy'
    ]
    
    for package in packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

def main():
    """Main entry point"""
    print("=" * 60)
    print("🏭 Manufacturing Batch Optimization Engine")
    print("=" * 60)
    print("\nThis application will:")
    print("1. Load and process manufacturing batch data")
    print("2. Train ML models to predict outcomes")
    print("3. Identify optimal 'Golden Batch' parameters")
    print("4. Provide optimization recommendations")
    print("\nStarting Streamlit app...\n")
    
    # Run streamlit app
    subprocess.run(["streamlit", "run", "app.py"])

if __name__ == "__main__":
    main()