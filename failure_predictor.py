# failure_predictor.py (UPDATED - Always fresh predictions)
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

class FailurePredictor:
    """
    Predicts machine failure probability and remaining useful life (RUL)
    based on continuous operation at current parameters
    """
    
    def __init__(self, models, golden_batch, feature_cols, df_history):
        self.models = models
        self.golden_batch = golden_batch
        self.feature_cols = feature_cols
        self.df_history = df_history
        
        # Import OptimizationEngine here to avoid circular imports
        from optimization_engine import OptimizationEngine
        self.optimization_engine = OptimizationEngine(models, golden_batch, feature_cols)
        
        # Failure thresholds (can be customized by user)
        self.thresholds = {
            'Hardness': {'min': 40, 'max': 90, 'critical': 35, 'unit': 'N'},
            'Friability': {'min': 0, 'max': 2.5, 'critical': 3.0, 'unit': '%'},
            'Disintegration_Time': {'min': 3, 'max': 15, 'critical': 20, 'unit': 'min'},
            'Temperature_C': {'min': 20, 'max': 70, 'critical': 80, 'unit': '°C'},
            'Pressure_Bar': {'min': 0.3, 'max': 2.0, 'critical': 2.5, 'unit': 'Bar'},
            'Motor_Speed_RPM': {'min': 400, 'max': 2000, 'critical': 2500, 'unit': 'RPM'},
            'Vibration_mm_s': {'min': 0, 'max': 1.2, 'critical': 1.8, 'unit': 'mm/s'},
            'Compression_Force_kN': {'min': 5, 'max': 25, 'critical': 30, 'unit': 'kN'}
        }
        
        # User-modifiable threshold multipliers
        self.threshold_multipliers = {
            'critical': 1.0,
            'warning': 0.8,
            'caution': 0.6
        }
        
        # Train degradation model
        self._train_degradation_model()
    
    def _train_degradation_model(self):
        """
        Train a model to predict how parameters degrade over time
        Uses historical data to learn degradation patterns
        """
        # Create synthetic degradation patterns from historical data
        np.random.seed(42)
        
        # Features: current parameter values + time
        self.degradation_model = RandomForestRegressor(n_estimators=50, random_state=42)
        
        # Generate training data for degradation patterns
        X_train = []
        y_train = []
        
        for _, row in self.df_history.iterrows():
            # Create degradation patterns for each parameter
            for param in ['Hardness', 'Friability', 'Disintegration_Time']:
                if param in row.index:
                    base_value = row[param]
                    # Simulate degradation over 200 time units
                    for t in range(1, 100):
                        # Add random degradation (non-linear)
                        if param == 'Hardness':
                            # Hardness decreases over time (wear)
                            degradation = base_value * (0.001 * t + 0.0001 * t**1.5) * np.random.uniform(0.8, 1.2)
                            new_value = base_value - degradation
                        else:
                            # Friability and disintegration increase over time
                            degradation = base_value * (0.001 * t + 0.0001 * t**1.5) * np.random.uniform(0.8, 1.2)
                            new_value = base_value + degradation
                        
                        X_train.append([base_value, t, hash(str(row.get('Batch_ID', ''))) % 100])
                        y_train.append(max(0, new_value))
        
        if len(X_train) > 10:
            self.degradation_model.fit(X_train, y_train)
            self.degradation_trained = True
        else:
            self.degradation_trained = False
    
    def update_thresholds(self, custom_thresholds):
        """Update failure thresholds with user-defined values"""
        for param, values in custom_thresholds.items():
            if param in self.thresholds:
                self.thresholds[param].update(values)
    
    def set_risk_levels(self, critical_mult=1.0, warning_mult=0.8, caution_mult=0.6):
        """Set risk level multipliers"""
        self.threshold_multipliers = {
            'critical': critical_mult,
            'warning': warning_mult,
            'caution': caution_mult
        }
    
    def predict_failure_probability(self, current_params, hours_of_operation=168):
        """
        Predict failure probability over specified operation period
        """
        # FRESH PREDICTION - Call optimization engine directly each time
        print("\n" + "="*50)
        print("DEBUG: Getting fresh predictions for:")
        print(f"Parameters: {current_params}")
        
        current_quality = self.optimization_engine.predict_batch_performance(current_params)
        
        print(f"Raw predictions from optimization engine: {current_quality}")
        print("="*50 + "\n")
    
    # Rest of your code...
        # FRESH PREDICTION - Call optimization engine directly each time
        current_quality = self.optimization_engine.predict_batch_performance(current_params)
        
        # Debug - print to console to verify fresh predictions
        print(f"Fresh prediction for params {current_params}: {current_quality}")
        
        failure_probabilities = {}
        time_to_failure = {}
        health_scores = {}
        warnings_list = []
        
        # Analyze each critical parameter
        for param, value in current_quality.items():
            if value is None:
                continue
                
            # Check against thresholds
            if param in self.thresholds:
                threshold = self.thresholds[param]
                
                # Calculate current health score (0-100%)
                if param == 'Hardness':  # Higher is better
                    if value < threshold['min'] * self.threshold_multipliers['caution']:
                        health = 0
                    elif value > threshold['max']:
                        health = 100
                    else:
                        health = (value - threshold['min']) / (threshold['max'] - threshold['min']) * 100
                else:  # Lower is better (Friability, Disintegration)
                    if value > threshold['max'] * self.threshold_multipliers['caution']:
                        health = 0
                    elif value < threshold['min']:
                        health = 100
                    else:
                        health = 100 - (value - threshold['min']) / (threshold['max'] - threshold['min']) * 100
                
                health_scores[param] = max(0, min(100, health))
                
                # Calculate failure probability based on health
                if health < 20:
                    prob = 0.9 + (20 - health) / 20 * 0.1  # 90-100%
                    if health < 15:
                        warnings_list.append(f"CRITICAL: {param} at {value:.2f}{threshold.get('unit', '')} (health: {health:.1f}%)")
                elif health < 40:
                    prob = 0.5 + (40 - health) / 20 * 0.4  # 50-90%
                    if health < 30:
                        warnings_list.append(f"HIGH: {param} degrading (health: {health:.1f}%)")
                elif health < 60:
                    prob = 0.2 + (60 - health) / 20 * 0.3  # 20-50%
                elif health < 80:
                    prob = 0.05 + (80 - health) / 20 * 0.15  # 5-20%
                else:
                    prob = max(0, (100 - health) / 100 * 0.05)  # 0-5%
                
                failure_probabilities[param] = prob
                
                # Estimate time to failure (hours) based on health
                if health < 20:
                    ttf = np.random.uniform(1, 12)  # 1-12 hours
                elif health < 40:
                    ttf = np.random.uniform(12, 48)  # 12-48 hours
                elif health < 60:
                    ttf = np.random.uniform(48, 120)  # 2-5 days
                elif health < 80:
                    ttf = np.random.uniform(120, 240)  # 5-10 days
                else:
                    ttf = np.random.uniform(240, 720)  # 10-30 days
                
                time_to_failure[param] = ttf
        
        # Calculate overall system health (worst-case)
        overall_health = min(health_scores.values()) if health_scores else 100
        
        # Calculate overall failure probability
        if failure_probabilities:
            overall_prob = 1 - np.prod([1 - p for p in failure_probabilities.values()])
        else:
            overall_prob = 0
        
        # Predict degradation trend
        degradation_trend = self._predict_degradation_trend(current_params, current_quality, hours_of_operation)
        
        return {
            'overall_health': overall_health,
            'overall_failure_probability': overall_prob,
            'parameter_health': health_scores,
            'parameter_failure_probs': failure_probabilities,
            'time_to_failure_hours': time_to_failure,
            'warnings': warnings_list,
            'degradation_trend': degradation_trend,
            'estimated_failure_date': self._estimate_failure_date(time_to_failure),
            'current_quality': current_quality,  # Now always fresh!
            'current_params': current_params
        }
    
    def _predict_degradation_trend(self, current_params, current_quality, hours):
        """Predict how parameters will degrade over specified hours"""
        if not self.degradation_trained:
            # Fallback: simple linear degradation
            trend_data = []
            intervals = [hours // 4, hours // 2, hours * 3 // 4, hours]
            
            for t in intervals:
                point = {'hours': t}
                for param, value in current_quality.items():
                    if value and param in ['Hardness', 'Friability', 'Disintegration_Time']:
                        if param == 'Hardness':
                            # Linear decrease
                            degraded = value * (1 - 0.001 * t)
                        else:
                            # Linear increase
                            degraded = value * (1 + 0.001 * t)
                        point[param] = max(0, degraded)
                trend_data.append(point)
            return trend_data
        
        # Use ML model for degradation prediction
        trend_data = []
        intervals = [hours // 4, hours // 2, hours * 3 // 4, hours]
        
        for t in intervals:
            point = {'hours': t}
            for param, value in current_quality.items():
                if value and param in ['Hardness', 'Friability', 'Disintegration_Time']:
                    # Create feature vector
                    features = [[value, t, hash(str(current_params)) % 100]]
                    try:
                        degraded = self.degradation_model.predict(features)[0]
                        point[param] = max(0, degraded)
                    except:
                        point[param] = value
            trend_data.append(point)
        
        return trend_data
    
    def _estimate_failure_date(self, time_to_failure):
        """Convert hours to estimated failure date"""
        if not time_to_failure:
            return "Unknown"
        
        # Use earliest failure time
        earliest_failure = min(time_to_failure.values())
        
        # Calculate date
        failure_date = datetime.now() + timedelta(hours=earliest_failure)
        
        # Format based on timeframe
        if earliest_failure < 24:
            return f"Today ({failure_date.strftime('%H:%M')})"
        elif earliest_failure < 168:
            return failure_date.strftime('%A, %B %d')
        else:
            return failure_date.strftime('%B %d, %Y')
    
    def simulate_what_if(self, base_params, modifications, hours):
        """
        Simulate what-if scenarios by modifying parameters
        modifications: dict of {param: new_value}
        """
        # Create modified parameters
        modified_params = base_params.copy()
        modified_params.update(modifications)
        
        # Predict for modified scenario (will use fresh predictions)
        return self.predict_failure_probability(modified_params, hours)