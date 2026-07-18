# golden_batch.py (updated)
import pandas as pd
import numpy as np

class GoldenBatchIdentifier:
    def __init__(self):
        self.golden_batch = {}
        self.top_batches = {}
        
    def identify_golden_batches(self, df, feature_cols, target_cols):
        """
        Identify top-performing batches based on multiple criteria
        """
        df = df.copy()
        
        # For Hardness - higher is better (tablets should be hard)
        if 'Hardness' in df.columns:
            df['Hardness_normalized'] = (df['Hardness'] - df['Hardness'].min()) / (df['Hardness'].max() - df['Hardness'].min())
        
        # For Friability - lower is better (less breakage)
        if 'Friability' in df.columns:
            df['Friability_normalized'] = 1 - ((df['Friability'] - df['Friability'].min()) / (df['Friability'].max() - df['Friability'].min()))
        
        # For Disintegration Time - moderate is better (not too fast, not too slow)
        if 'Disintegration_Time' in df.columns:
            mean_time = df['Disintegration_Time'].mean()
            df['Disintegration_normalized'] = 1 - abs(df['Disintegration_Time'] - mean_time) / (df['Disintegration_Time'].max() - df['Disintegration_Time'].min())
        
        # For Content Uniformity - higher is better (consistent drug content)
        if 'Content_Uniformity' in df.columns:
            df['Uniformity_normalized'] = (df['Content_Uniformity'] - df['Content_Uniformity'].min()) / (df['Content_Uniformity'].max() - df['Content_Uniformity'].min())
        
        # For Dissolution Rate - higher is better (faster drug release)
        if 'Dissolution_Rate' in df.columns:
            df['Dissolution_normalized'] = (df['Dissolution_Rate'] - df['Dissolution_Rate'].min()) / (df['Dissolution_Rate'].max() - df['Dissolution_Rate'].min())
        
        # For Tablet Weight - target range (assume target is mean)
        if 'Tablet_Weight' in df.columns:
            target_weight = df['Tablet_Weight'].mean()
            weight_range = df['Tablet_Weight'].max() - df['Tablet_Weight'].min()
            df['Weight_normalized'] = 1 - abs(df['Tablet_Weight'] - target_weight) / weight_range if weight_range > 0 else 1
        
        # Calculate composite score using available metrics
        available_norm_cols = [col for col in df.columns if '_normalized' in col]
        
        if available_norm_cols:
            # Equal weights for all available normalized metrics
            weight_per_col = 1 / len(available_norm_cols)
            df['Composite_Score'] = sum(df[col] * weight_per_col for col in available_norm_cols)
        else:
            # If no normalized columns, create a simple score
            df['Composite_Score'] = 1.0
        
        # Find top batches by each criterion
        self.top_batches = {}
        
        if 'Composite_Score' in df.columns:
            self.top_batches['best_composite'] = df.nlargest(5, 'Composite_Score')[['Batch_ID'] + feature_cols[:5] + target_cols[:3]]
        
        if 'Hardness' in df.columns:
            self.top_batches['highest_hardness'] = df.nlargest(5, 'Hardness')[['Batch_ID'] + feature_cols[:3] + ['Hardness']]
        
        if 'Friability' in df.columns:
            self.top_batches['lowest_friability'] = df.nsmallest(5, 'Friability')[['Batch_ID'] + feature_cols[:3] + ['Friability']]
        
        if 'Content_Uniformity' in df.columns:
            self.top_batches['best_uniformity'] = df.nlargest(5, 'Content_Uniformity')[['Batch_ID'] + feature_cols[:3] + ['Content_Uniformity']]
        
        # Define the golden batch as the one with highest composite score
        if 'Composite_Score' in df.columns and len(df) > 0:
            golden_row = df.nlargest(1, 'Composite_Score').iloc[0]
            
            self.golden_batch = {
                'batch_id': golden_row['Batch_ID'],
                'phase': golden_row['Phase'] if 'Phase' in golden_row else 'Unknown',
                'parameters': {col: golden_row[col] for col in feature_cols if col in golden_row.index},
                'outcomes': {col: golden_row[col] for col in target_cols if col in golden_row.index},
                'composite_score': golden_row['Composite_Score']
            }
        else:
            # Fallback: use first row
            self.golden_batch = {
                'batch_id': df.iloc[0]['Batch_ID'] if 'Batch_ID' in df.columns else 'Unknown',
                'phase': 'Unknown',
                'parameters': {},
                'outcomes': {},
                'composite_score': 0
            }
        
        return self.golden_batch, self.top_batches
    
    def compare_with_golden(self, batch_params, feature_cols):
        """
        Compare a batch configuration with golden batch
        Returns differences and recommendations
        """
        if not self.golden_batch:
            return None
        
        comparison = {}
        recommendations = []
        
        for param in feature_cols:
            if param in batch_params and param in self.golden_batch['parameters']:
                current = batch_params.get(param, 0)
                golden = self.golden_batch['parameters'].get(param, 0)
                
                if golden != 0:
                    diff = current - golden
                    diff_pct = (diff / golden) * 100
                    
                    comparison[param] = {
                        'current': current,
                        'golden': golden,
                        'difference': diff,
                        'difference_pct': diff_pct
                    }
                    
                    # Generate recommendation based on difference
                    if abs(diff_pct) > 5:  # More than 5% difference
                        direction = "Increase" if diff < 0 else "Decrease"
                        recommendations.append({
                            'parameter': param,
                            'action': direction,
                            'amount': abs(diff),
                            'amount_pct': abs(diff_pct),
                            'target': golden
                        })
        
        return {
            'comparison': comparison,
            'recommendations': recommendations
        }