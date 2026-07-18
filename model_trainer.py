# model_trainer.py (updated section for target columns)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.feature_importance = {}
        self.metrics = {}
        
    def prepare_data(self, df, target_cols, feature_cols):
        """Prepare data for modeling"""
        # Use only numeric features
        numeric_features = [col for col in feature_cols if col in df.columns and df[col].dtype in ['int64', 'float64']]
        
        X = df[numeric_features].copy()
        y_dict = {}
        
        # Define which targets to predict (focus on key quality metrics)
        key_targets = ['Hardness', 'Friability', 'Disintegration_Time']
        available_targets = [t for t in key_targets if t in df.columns]
        
        for target in available_targets:
            y_dict[target] = df[target].values
        
        # Train-test split
        X_train, X_test = train_test_split(
            X, test_size=0.2, random_state=42
        )
        
        train_indices = X_train.index
        test_indices = X_test.index
        
        y_train_dict = {}
        y_test_dict = {}
        
        for target in available_targets:
            y_train_dict[target] = df.loc[train_indices, target].values
            y_test_dict[target] = df.loc[test_indices, target].values
        
        print(f"\n📊 Training data shape: {X_train.shape}")
        print(f"🧪 Test data shape: {X_test.shape}")
        print(f"🎯 Targets: {available_targets}")
        
        return X_train, X_test, y_train_dict, y_test_dict
    
    def train_models(self, X_train, y_train_dict, X_test, y_test_dict):
        """Train multiple models for each target"""
        model_types = {
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
            'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
        }
        
        results = {}
        
        for target, y_train in y_train_dict.items():
            if target not in y_test_dict:
                continue
                
            y_test = y_test_dict[target]
            
            print(f"\n{'='*50}")
            print(f"🎯 Training models for: {target}")
            print(f"{'='*50}")
            
            target_results = {}
            
            for model_name, model in model_types.items():
                try:
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Predictions
                    y_pred_train = model.predict(X_train)
                    y_pred_test = model.predict(X_test)
                    
                    # Metrics
                    train_r2 = r2_score(y_train, y_pred_train)
                    test_r2 = r2_score(y_test, y_pred_test)
                    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
                    mae = mean_absolute_error(y_test, y_pred_test)
                    
                    # Cross-validation (only if enough samples)
                    if len(X_train) >= 10:
                        cv_scores = cross_val_score(model, X_train, y_train, cv=min(5, len(X_train)), scoring='r2')
                        cv_mean = cv_scores.mean()
                        cv_std = cv_scores.std()
                    else:
                        cv_mean = None
                        cv_std = None
                    
                    target_results[model_name] = {
                        'model': model,
                        'train_r2': train_r2,
                        'test_r2': test_r2,
                        'rmse': rmse,
                        'mae': mae,
                        'cv_mean': cv_mean,
                        'cv_std': cv_std,
                        'predictions': y_pred_test,
                        'actual': y_test
                    }
                    
                    print(f"\n  📍 {model_name}:")
                    print(f"     Train R²: {train_r2:.3f}")
                    print(f"     Test R²:  {test_r2:.3f}")
                    print(f"     RMSE:     {rmse:.3f}")
                    print(f"     MAE:      {mae:.3f}")
                    
                except Exception as e:
                    print(f"  ❌ Error training {model_name} for {target}: {e}")
            
            if target_results:
                # Store best model for this target
                best_model_name = max(target_results, key=lambda x: target_results[x]['test_r2'])
                results[target] = {
                    'best_model': target_results[best_model_name]['model'],
                    'best_model_name': best_model_name,
                    'all_models': target_results,
                    'feature_importance': self.get_feature_importance(
                        target_results[best_model_name]['model'], 
                        X_train.columns
                    )
                }
                
                # Store feature importance
                self.feature_importance[target] = results[target]['feature_importance']
        
        self.models = results
        return results
    
    def get_feature_importance(self, model, feature_names):
        """Extract feature importance from model"""
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        else:
            return None
        
        # Create dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save_models(self, filepath='models/'):
        """Save trained models"""
        import os
        os.makedirs(filepath, exist_ok=True)
        
        for target, model_info in self.models.items():
            joblib.dump(
                model_info['best_model'], 
                f"{filepath}/{target}_model.pkl"
            )
            print(f"✅ Saved {target} model")
        
        # Save feature importance
        for target, imp_df in self.feature_importance.items():
            if imp_df is not None:
                imp_df.to_csv(f"{filepath}/{target}_feature_importance.csv")