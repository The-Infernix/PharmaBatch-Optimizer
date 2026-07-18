# debug_test.py
import pandas as pd
import numpy as np
from optimization_engine import OptimizationEngine
from model_trainer import ModelTrainer
from data_processor import DataProcessor
import joblib
import os

print("="*60)
print("🔍 DEBUG TEST - Checking Prediction Pipeline")
print("="*60)

# 1. Load the data and models
print("\n1️⃣ Loading data and models...")

# Load your data (adjust paths as needed)
processor = DataProcessor()
process_df = processor.load_process_data('_h_batch_process_data.xlsx')
production_df = processor.load_production_data('_h_batch_production_data.xlsx')
merged_df = processor.merge_datasets()
feature_cols, target_cols, _ = processor.identify_feature_columns()

# Load trained models from session or train new ones
models_dir = 'models/'
if os.path.exists(models_dir):
    print("Loading saved models...")
    trainer = ModelTrainer()
    trainer.load_models(models_dir)
else:
    print("Training new models...")
    trainer = ModelTrainer()
    X_train, X_test, y_train_dict, y_test_dict = trainer.prepare_data(
        merged_df, target_cols, feature_cols
    )
    trainer.train_models(X_train, y_train_dict, X_test, y_test_dict)
    trainer.save_models(models_dir)

# 2. Create golden batch (simplified)
print("\n2️⃣ Creating golden batch reference...")
golden_batch = {
    'batch_id': 'G001',
    'parameters': {col: merged_df[col].mean() for col in feature_cols[:5]},
    'outcomes': {col: merged_df[col].mean() for col in target_cols[:3]}
}

# 3. Initialize optimization engine
print("\n3️⃣ Initializing Optimization Engine...")
opt_engine = OptimizationEngine(trainer.models, golden_batch, feature_cols)

# 4. Test with different parameter combinations
print("\n4️⃣ Testing predictions with different parameters...")
print("-" * 40)

test_cases = [
    {
        'name': 'Test 1 - Low values',
        'params': {
            'Temperature_C': 35.0,
            'Pressure_Bar': 0.6,
            'Motor_Speed_RPM': 600.0,
            'Humidity_Percent': 25.0,
            'Compression_Force_kN': 8.0
        }
    },
    {
        'name': 'Test 2 - Medium values',
        'params': {
            'Temperature_C': 45.0,
            'Pressure_Bar': 0.9,
            'Motor_Speed_RPM': 900.0,
            'Humidity_Percent': 35.0,
            'Compression_Force_kN': 12.0
        }
    },
    {
        'name': 'Test 3 - High values',
        'params': {
            'Temperature_C': 65.0,
            'Pressure_Bar': 1.5,
            'Motor_Speed_RPM': 1500.0,
            'Humidity_Percent': 55.0,
            'Compression_Force_kN': 22.0
        }
    }
]

for test in test_cases:
    print(f"\n📌 {test['name']}:")
    print(f"   Parameters: {test['params']}")
    
    # Get predictions
    predictions = opt_engine.predict_batch_performance(test['params'])
    
    print(f"   Predictions: {predictions}")
    
    # Check if predictions are varying
    if all(v == list(predictions.values())[0] for v in predictions.values() if v is not None):
        print("   ⚠️ WARNING: All predictions are the same value!")
    else:
        print("   ✅ Predictions are varying - good!")

# 5. Test feature vector creation
print("\n" + "="*60)
print("5️⃣ Testing feature vector creation...")
print("="*60)

# Check if feature order is consistent
sample_params = test_cases[0]['params']
feature_vector = []
for col in feature_cols:
    if col in sample_params:
        feature_vector.append(sample_params[col])
    else:
        feature_vector.append(0)

print(f"Feature columns order: {feature_cols[:5]}")
print(f"Feature vector: {feature_vector}")
print(f"Feature vector shape: {np.array(feature_vector).shape}")

# 6. Direct model prediction test
print("\n" + "="*60)
print("6️⃣ Direct model prediction test...")
print("="*60)

# Get the actual model for Hardness
if 'Hardness' in trainer.models:
    hardness_model = trainer.models['Hardness']['best_model']
    print(f"Hardness model type: {type(hardness_model)}")
    
    # Create feature array in correct format
    X_test = np.array([feature_vector])
    print(f"X_test shape: {X_test.shape}")
    
    try:
        direct_pred = hardness_model.predict(X_test)
        print(f"Direct model prediction for Hardness: {direct_pred[0]}")
    except Exception as e:
        print(f"Error in direct prediction: {e}")

print("\n✅ Debug test complete!")