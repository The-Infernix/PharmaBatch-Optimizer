# optimization_engine.py (UPDATED with Deviation Alert and Multi-Objective Optimization)
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

class OptimizationEngine:
    def __init__(self, models, golden_batch, feature_cols):
        self.models = models
        self.golden_batch = golden_batch
        self.feature_cols = feature_cols
        
# In optimization_engine.py, update the predict_batch_performance method:

    def predict_batch_performance(self, batch_params):
        """Predict yield, quality, and energy for a given batch configuration"""
        
        # Get ALL feature columns in the correct order
        feature_values = []
        for col in self.feature_cols:
            if col in batch_params:
                feature_values.append(batch_params[col])
            else:
                # For missing features, use golden batch values or means
                if col in self.golden_batch['parameters']:
                    feature_values.append(self.golden_batch['parameters'][col])
                else:
                    # Last resort - use 0 (but better to use reasonable defaults)
                    feature_values.append(0)
        
        # Reshape for prediction
        features = np.array(feature_values).reshape(1, -1)
        
        print(f"DEBUG - Complete feature vector ({len(feature_values)} features): {features}")
        
        predictions = {}
        
        # Predict using best models
        for target in ['Hardness', 'Friability', 'Disintegration_Time']:
            if target in self.models:
                model_info = self.models[target]
                if 'best_model' in model_info:
                    pred = model_info['best_model'].predict(features)[0]
                    predictions[target] = max(0, pred)
                    print(f"DEBUG - {target} prediction: {pred}")
                else:
                    predictions[target] = None
        
        return predictions
    
    def detect_deviations(self, current_params):
        """
        Detect deviations from golden batch with severity levels
        Returns detailed deviation alerts
        """
        deviations = []
        
        for param in self.feature_cols:
            if param in current_params and param in self.golden_batch['parameters']:
                current = current_params.get(param, 0)
                golden = self.golden_batch['parameters'].get(param, 0)
                
                if golden != 0:
                    diff = current - golden
                    diff_pct = (diff / golden) * 100
                    
                    # Determine severity based on deviation percentage
                    if abs(diff_pct) > 25:
                        severity = "CRITICAL"
                        icon = "🚨"
                    elif abs(diff_pct) > 15:
                        severity = "HIGH"
                        icon = "⚠️"
                    elif abs(diff_pct) > 8:
                        severity = "MODERATE"
                        icon = "⚡"
                    elif abs(diff_pct) > 3:
                        severity = "LOW"
                        icon = "ℹ️"
                    else:
                        continue  # Skip minor deviations
                    
                    # Predict impact on quality
                    impact = self._predict_impact(param, diff)
                    
                    deviations.append({
                        'parameter': param,
                        'current': current,
                        'golden': golden,
                        'difference': diff,
                        'deviation_percentage': abs(diff_pct),
                        'direction': 'higher' if diff > 0 else 'lower',
                        'severity': severity,
                        'icon': icon,
                        'impact': impact
                    })
        
        # Sort by severity (CRITICAL first)
        severity_order = {'CRITICAL': 0, 'HIGH': 1, 'MODERATE': 2, 'LOW': 3}
        deviations.sort(key=lambda x: severity_order.get(x['severity'], 4))
        
        return deviations
    
    def _predict_impact(self, param, change):
        """
        Predict quality impact based on parameter change
        Uses feature importance to estimate impact
        """
        impact = {}
        
        # Simple rule-based impact prediction
        # In reality, this would use model gradients or SHAP values
        if 'Temperature' in param:
            impact = {
                'Hardness': change * 0.3,  # Temperature increase usually increases hardness
                'Friability': change * 0.2,  # But may increase friability
                'Disintegration_Time': change * 0.15
            }
        elif 'Pressure' in param:
            impact = {
                'Hardness': change * 0.25,
                'Friability': -change * 0.1,  # Higher pressure reduces friability
                'Disintegration_Time': change * 0.1
            }
        elif 'Speed' in param:
            impact = {
                'Hardness': -change * 0.2,  # Higher speed may reduce hardness
                'Friability': change * 0.3,  # Increases friability
                'Disintegration_Time': -change * 0.1
            }
        elif 'Moisture' in param:
            impact = {
                'Hardness': -change * 0.4,  # Moisture severely impacts hardness
                'Friability': change * 0.5,  # Greatly increases friability
                'Disintegration_Time': change * 0.3
            }
        else:
            impact = {
                'Hardness': change * 0.1,
                'Friability': change * 0.1,
                'Disintegration_Time': change * 0.1
            }
        
        return impact
    
    def multi_objective_optimization(self, current_params, bounds=None):
        """
        Perform multi-objective optimization to find best parameters
        Optimizes for: maximize hardness, minimize friability, optimal disintegration
        """
        if bounds is None:
            # Default bounds (±30% from current or golden)
            bounds = []
            for param in self.feature_cols:
                if param in current_params:
                    base_value = current_params[param]
                else:
                    base_value = self.golden_batch['parameters'].get(param, 50)
                
                # Allow ±20% adjustment
                lower = base_value * 0.8
                upper = base_value * 1.2
                bounds.append((lower, upper))
        
        # Define objective weights for multi-objective optimization
        weights = {
            'Hardness': 0.4,           # 40% weight - maximize
            'Friability': -0.35,        # 35% weight - minimize (negative)
            'Disintegration_Time': -0.25 # 25% weight - minimize (negative, want faster disintegration)
        }
        
        # Objective function (to maximize)
        def objective(x):
            params = dict(zip(self.feature_cols, x))
            pred = self.predict_batch_performance(params)
            
            if None in pred.values():
                return -1e6  # Penalize invalid predictions
            
            # Normalize predictions (simple scaling based on golden batch)
            hardness_score = pred['Hardness'] / self.golden_batch['outcomes'].get('Hardness', 100)
            friability_score = 1 - (pred['Friability'] / self.golden_batch['outcomes'].get('Friability', 5))
            disintegration_score = 1 - (pred['Disintegration_Time'] / self.golden_batch['outcomes'].get('Disintegration_Time', 20))
            
            # Clamp scores to reasonable range
            hardness_score = max(0.5, min(1.5, hardness_score))
            friability_score = max(0.5, min(1.5, friability_score))
            disintegration_score = max(0.5, min(1.5, disintegration_score))
            
            # Calculate weighted composite score
            composite = (weights['Hardness'] * hardness_score + 
                        weights['Friability'] * friability_score + 
                        weights['Disintegration_Time'] * disintegration_score)
            
            return -composite  # Minimize negative composite
        
        # Run optimization with multiple starting points to avoid local minima
        best_result = None
        best_score = float('inf')
        
        # Try different starting points
        start_points = [
            [current_params.get(param, self.golden_batch['parameters'].get(param, 50)) 
             for param in self.feature_cols],  # Current
            [self.golden_batch['parameters'].get(param, 50) 
             for param in self.feature_cols],  # Golden
            [self.golden_batch['parameters'].get(param, 50) * 0.9 
             for param in self.feature_cols],  # 10% below golden
            [self.golden_batch['parameters'].get(param, 50) * 1.1 
             for param in self.feature_cols],  # 10% above golden
        ]
        
        for x0 in start_points:
            try:
                result = minimize(
                    objective, 
                    x0, 
                    method='L-BFGS-B',
                    bounds=bounds,
                    options={'maxiter': 100}
                )
                
                if result.fun < best_score:
                    best_score = result.fun
                    best_result = result
            except:
                continue
        
        if best_result is None:
            # Fallback to grid search
            return self._grid_search_optimization(current_params)
        
        # Extract optimal parameters
        optimal_params = dict(zip(self.feature_cols, best_result.x))
        
        # Predict outcomes for optimal parameters
        optimal_pred = self.predict_batch_performance(optimal_params)
        current_pred = self.predict_batch_performance(current_params)
        
        # Calculate improvements
        improvements = {}
        for metric in ['Hardness', 'Friability', 'Disintegration_Time']:
            if metric in current_pred and metric in optimal_pred:
                if current_pred[metric] and optimal_pred[metric]:
                    if metric == 'Hardness':  # Higher is better
                        imp = ((optimal_pred[metric] - current_pred[metric]) / current_pred[metric]) * 100
                    else:  # Lower is better for Friability and Disintegration
                        imp = ((current_pred[metric] - optimal_pred[metric]) / current_pred[metric]) * 100
                    improvements[metric] = imp
        
        return {
            'optimal_parameters': optimal_params,
            'current_prediction': current_pred,
            'optimal_prediction': optimal_pred,
            'improvements': improvements
        }
    
    def _grid_search_optimization(self, current_params):
        """Simple grid search as fallback optimization method"""
        best_score = -np.inf
        best_params = current_params.copy()
        
        # Get base values
        base_temp = current_params.get('Temperature_C', 50)
        base_pressure = current_params.get('Pressure_Bar', 1.0)
        base_speed = current_params.get('Motor_Speed_RPM', 1000)
        
        # Simple grid search
        for temp_delta in [-5, -2, 0, 2, 5]:
            for pressure_delta in [-0.2, -0.1, 0, 0.1, 0.2]:
                for speed_delta in [-50, -20, 0, 20, 50]:
                    
                    test_params = current_params.copy()
                    if 'Temperature_C' in test_params:
                        test_params['Temperature_C'] = base_temp + temp_delta
                    if 'Pressure_Bar' in test_params:
                        test_params['Pressure_Bar'] = base_pressure + pressure_delta
                    if 'Motor_Speed_RPM' in test_params:
                        test_params['Motor_Speed_RPM'] = base_speed + speed_delta
                    
                    # Predict outcomes
                    pred = self.predict_batch_performance(test_params)
                    
                    if None in pred.values():
                        continue
                    
                    # Calculate score
                    hardness_score = pred['Hardness'] / 100
                    friability_score = 1 - (pred['Friability'] / 5)
                    disintegration_score = 1 - (pred['Disintegration_Time'] / 20)
                    
                    score = (0.4 * hardness_score + 
                            0.35 * friability_score + 
                            0.25 * disintegration_score)
                    
                    if score > best_score:
                        best_score = score
                        best_params = test_params
        
        # Predict for best params
        best_pred = self.predict_batch_performance(best_params)
        current_pred = self.predict_batch_performance(current_params)
        
        # Calculate improvements
        improvements = {}
        for metric in ['Hardness', 'Friability', 'Disintegration_Time']:
            if metric in current_pred and metric in best_pred:
                if current_pred[metric] and best_pred[metric]:
                    if metric == 'Hardness':
                        imp = ((best_pred[metric] - current_pred[metric]) / current_pred[metric]) * 100
                    else:
                        imp = ((current_pred[metric] - best_pred[metric]) / current_pred[metric]) * 100
                    improvements[metric] = imp
        
        return {
            'optimal_parameters': best_params,
            'current_prediction': current_pred,
            'optimal_prediction': best_pred,
            'improvements': improvements
        }
    
    def generate_recommendations(self, current_params):
        """
        Generate optimization recommendations for a new batch
        """
        # Predict current performance
        current_pred = self.predict_batch_performance(current_params)
        
        # Detect deviations
        deviations = self.detect_deviations(current_params)
        
        # Run multi-objective optimization
        optimization_result = self.multi_objective_optimization(current_params)
        
        # Compare with golden batch
        comparison = self._compare_with_golden(current_params)
        
        # Generate parameter adjustments
        adjustments = self._calculate_adjustments(current_params, optimization_result['optimal_parameters'])
        
        # Estimate energy savings
        energy_savings = self._estimate_energy_savings(current_params, current_pred)
        
        return {
            'current_parameters': current_params,
            'predicted_performance': current_pred,
            'golden_batch': self.golden_batch,
            'deviations': deviations,
            'optimization_result': optimization_result,
            'comparison': comparison,
            'recommended_adjustments': adjustments,
            'energy_savings_estimate': energy_savings
        }
    
    def _compare_with_golden(self, current_params):
        """Compare current parameters with golden batch"""
        comparison = {}
        
        for param in self.feature_cols:
            if param in current_params and param in self.golden_batch['parameters']:
                current = current_params.get(param, 0)
                golden = self.golden_batch['parameters'].get(param, 0)
                
                if golden != 0:
                    diff = current - golden
                    diff_pct = (diff / golden) * 100
                    
                    comparison[param] = {
                        'current': current,
                        'golden': golden,
                        'difference': diff,
                        'difference_pct': diff_pct,
                        'within_range': abs(diff_pct) <= 10
                    }
        
        return comparison
    
    def _calculate_adjustments(self, current_params, optimal_params):
        """Calculate parameter adjustments based on optimization results"""
        adjustments = []
        
        for param in self.feature_cols:
            if param in current_params and param in optimal_params:
                current = current_params[param]
                optimal = optimal_params[param]
                
                diff = optimal - current
                
                if abs(diff) > 0.01 * abs(current):  # Significant difference
                    action = "Increase" if diff > 0 else "Decrease"
                    adjustments.append({
                        'parameter': param,
                        'action': action,
                        'amount': abs(diff),
                        'amount_pct': abs(diff / current * 100) if current != 0 else 0,
                        'from': current,
                        'to': optimal
                    })
        
        return adjustments
    
    def _estimate_energy_savings(self, current_params, current_pred):
        """Estimate potential energy savings by moving to optimal parameters"""
        if 'Power_Consumption_kW' not in self.feature_cols:
            return None
        
        # Simple energy model (in reality, would use trained model)
        current_power = current_params.get('Power_Consumption_kW', 2.0)
        
        # Estimate optimal power based on other parameters
        optimal_power = current_power * 0.85  # Assume 15% savings potential
        
        energy_saved = max(0, current_power - optimal_power)
        savings_pct = (energy_saved / current_power) * 100 if current_power > 0 else 0
        
        # Estimate cost savings (assuming $0.12 per kWh and 8-hour batch)
        cost_savings = energy_saved * 8 * 0.12
        
        return {
            'current_energy': current_power * 8,  # kWh per batch
            'optimal_energy': optimal_power * 8,
            'energy_saved': energy_saved * 8,
            'savings_percentage': savings_pct,
            'estimated_cost_savings': cost_savings,
            'unit': 'kWh/batch'
        }