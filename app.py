# app.py (COMPLETE FIXED VERSION)
import streamlit as st
import time
import pandas as pd
import numpy as np
from datetime import datetime
from failure_predictor import FailurePredictor
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os

# Import our modules
# Import our modules
from data_processor import DataProcessor
from model_trainer import ModelTrainer
from golden_batch import GoldenBatchIdentifier
from optimization_engine import OptimizationEngine
# from failure_predictor import FailurePredictor
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="Batch Optimization Engine",
    page_icon="🏭",
    layout="wide"
)

# Title
st.title("🏭 AI-Driven Manufacturing Batch Optimization Engine")
st.markdown("---")

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'golden_batch' not in st.session_state:
    st.session_state.golden_batch = None
if 'optimization_engine' not in st.session_state:
    st.session_state.optimization_engine = None
if 'feature_cols' not in st.session_state:
    st.session_state.feature_cols = []
if 'target_cols' not in st.session_state:
    st.session_state.target_cols = []

# Sidebar
with st.sidebar:
    st.header("📊 Data & Model Controls")
    
    # File uploaders
    st.subheader("Upload Excel Files")
    process_file = st.file_uploader("Upload Process Data Excel", type=['xlsx', 'xls'])
    production_file = st.file_uploader("Upload Production Data Excel", type=['xlsx', 'xls'])
    
    if process_file is not None and production_file is not None:
        if st.button("🔄 Load & Process Data", use_container_width=True):
            with st.spinner("Loading data..."):
                processor = DataProcessor()
                
                # Load from uploaded files
                process_df = processor.load_process_data(process_file)
                production_df = processor.load_production_data(production_file)
                
                # Explore datasets
                processor.explore_datasets()
                
                # Merge and process
                merged_df = processor.merge_datasets()
                merged_df = processor.handle_missing_values()
                
                # Automatically identify features
                feature_cols, target_cols, energy_cols = processor.identify_feature_columns()
                
                # Prepare features
                merged_df = processor.prepare_features(feature_cols)
                
                st.session_state.processor = processor
                st.session_state.merged_df = merged_df
                st.session_state.feature_cols = feature_cols
                st.session_state.target_cols = target_cols
                st.session_state.energy_cols = energy_cols
                st.session_state.data_loaded = True
                
                st.success(f"✅ Data loaded successfully! {len(merged_df)} batches processed")

# Main content
if st.session_state.data_loaded:
    df = st.session_state.merged_df
    
    # Display summary metrics based on actual columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Batches", len(df))
    
    with col2:
        if 'Hardness' in df.columns:
            st.metric("Avg Hardness", f"{df['Hardness'].mean():.1f} N")
        elif 'Tablet_Weight' in df.columns:
            st.metric("Avg Tablet Weight", f"{df['Tablet_Weight'].mean():.1f} mg")
    
    with col3:
        if 'Friability' in df.columns:
            st.metric("Avg Friability", f"{df['Friability'].mean():.2f}%")
        elif 'Disintegration_Time' in df.columns:
            st.metric("Avg Disintegration", f"{df['Disintegration_Time'].mean():.1f} min")
    
    with col4:
        if 'Content_Uniformity' in df.columns:
            st.metric("Avg Uniformity", f"{df['Content_Uniformity'].mean():.1f}%")
        elif 'Dissolution_Rate' in df.columns:
            st.metric("Avg Dissolution", f"{df['Dissolution_Rate'].mean():.1f}%")
    
    st.markdown("---")
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "📈 Data Explorer", 
        "🤖 Model Training", 
        "🏆 Golden Batch",
        "⚙️ Optimization Engine",
        "📊 Visualizations",
        "🚨 Failure Prediction",
        "🔑 API Management",
        "📡 Real-Time Monitor"  # New tab
    ])
    
    with tab1:
        st.subheader("Batch Data Overview")
        
        # Show data
        display_cols = ['Batch_ID', 'Phase'] + st.session_state.feature_cols[:5] + st.session_state.target_cols[:3]
        display_cols = [col for col in display_cols if col in df.columns]
        
        st.dataframe(
            df[display_cols].head(10),
            use_container_width=True
        )
        
        # Summary statistics
        st.subheader("Summary Statistics")
        stats_cols = st.session_state.feature_cols[:8] + st.session_state.target_cols[:5]
        stats_cols = [col for col in stats_cols if col in df.columns]
        
        st.dataframe(
            df[stats_cols].describe(),
            use_container_width=True
        )
    
    with tab2:
        st.subheader("Model Training")
        
        if st.button("🚀 Train Models", use_container_width=True):
            with st.spinner("Training models..."):
                trainer = ModelTrainer()
                
                # Prepare data
                X_train, X_test, y_train_dict, y_test_dict = trainer.prepare_data(
                    df, 
                    st.session_state.target_cols, 
                    st.session_state.feature_cols
                )
                
                # Train models
                results = trainer.train_models(
                    X_train, y_train_dict, X_test, y_test_dict
                )
                
                st.session_state.trainer = trainer
                st.session_state.models_trained = True
                
                st.success("✅ Models trained successfully!")
        
        if st.session_state.models_trained:
            st.subheader("Model Performance Metrics")
            
            trainer = st.session_state.trainer
            
            # Create a metrics summary table
            metrics_data = []
            for target, model_info in trainer.models.items():
                best_model = model_info['best_model_name']
                metrics = model_info['all_models'][best_model]
                metrics_data.append({
                    'Target': target,
                    'Best Model': best_model,
                    'Train R²': f"{metrics['train_r2']:.3f}",
                    'Test R²': f"{metrics['test_r2']:.3f}",
                    'RMSE': f"{metrics['rmse']:.3f}"
                })
            
            if metrics_data:
                st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)
            
            # Feature importance in tabs
            if trainer.feature_importance:
                st.subheader("Feature Importance")
                
                # Create tabs for each target
                imp_tabs = st.tabs(list(trainer.feature_importance.keys()))
                
                for i, (target, imp_df) in enumerate(trainer.feature_importance.items()):
                    with imp_tabs[i]:
                        if imp_df is not None:
                            col1, col2 = st.columns([1, 1])
                            
                            with col1:
                                st.markdown("**Top Features**")
                                st.dataframe(imp_df.head(10), use_container_width=True, hide_index=True)
                            
                            with col2:
                                st.markdown("**Feature Weights**")
                                # Simple horizontal bar using markdown
                                for _, row in imp_df.head(5).iterrows():
                                    feature = row['feature']
                                    importance = row['importance']
                                    bar_length = int(importance * 20)
                                    st.markdown(f"**{feature}**")
                                    st.markdown(f"`{'█' * bar_length}{'░' * (20-bar_length)}` {importance:.3f}")
    
    with tab3:
        st.subheader("🏆 Golden Batch Identification")
        
        if st.button("🔍 Find Golden Batch", use_container_width=True):
            identifier = GoldenBatchIdentifier()
            
            golden_batch, top_batches = identifier.identify_golden_batches(
                df, 
                st.session_state.feature_cols, 
                st.session_state.target_cols
            )
            
            st.session_state.golden_batch = golden_batch
            st.session_state.top_batches = top_batches
            
            st.success("✅ Golden batch identified!")
        
        if st.session_state.golden_batch:
            golden = st.session_state.golden_batch
            
            st.markdown("### Golden Batch Signature")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Optimal Parameters:**")
                for param, value in golden['parameters'].items():
                    if param in st.session_state.feature_cols[:8]:
                        # Add units based on parameter
                        if 'Temperature' in param:
                            st.write(f"- {param}: {value:.2f} °C")
                        elif 'Pressure' in param:
                            st.write(f"- {param}: {value:.2f} Bar")
                        elif 'Speed' in param:
                            st.write(f"- {param}: {value:.1f} RPM")
                        elif 'Force' in param:
                            st.write(f"- {param}: {value:.2f} kN")
                        else:
                            st.write(f"- {param}: {value:.2f}")
            
            with col2:
                st.markdown("**Expected Outcomes:**")
                for outcome, value in golden['outcomes'].items():
                    if outcome in st.session_state.target_cols[:5]:
                        # Add units based on outcome
                        if outcome == 'Hardness':
                            st.write(f"- {outcome}: {value:.1f} N")
                        elif outcome == 'Friability':
                            st.write(f"- {outcome}: {value:.2f}%")
                        elif outcome == 'Disintegration_Time':
                            st.write(f"- {outcome}: {value:.1f} min")
                        elif outcome == 'Dissolution_Rate':
                            st.write(f"- {outcome}: {value:.1f}%")
                        elif outcome == 'Content_Uniformity':
                            st.write(f"- {outcome}: {value:.1f}%")
                        else:
                            st.write(f"- {outcome}: {value:.2f}")
            
            st.markdown(f"**Batch ID:** {golden['batch_id']}")
            st.markdown(f"**Phase:** {golden['phase']}")
            st.markdown(f"**Composite Score:** {golden['composite_score']:.3f}")
            
            # Top batches
            st.subheader("Top Performing Batches")
            
            if st.session_state.top_batches:
                tabs = st.tabs(["Best Composite", "Best Hardness", "Best Friability", "Best Uniformity"])
                
                with tabs[0]:
                    if 'best_composite' in st.session_state.top_batches:
                        st.dataframe(st.session_state.top_batches['best_composite'])
                with tabs[1]:
                    if 'highest_hardness' in st.session_state.top_batches:
                        st.dataframe(st.session_state.top_batches['highest_hardness'])
                with tabs[2]:
                    if 'lowest_friability' in st.session_state.top_batches:
                        st.dataframe(st.session_state.top_batches['lowest_friability'])
                with tabs[3]:
                    if 'best_uniformity' in st.session_state.top_batches:
                        st.dataframe(st.session_state.top_batches['best_uniformity'])
    
    with tab4:
        if st.session_state.models_trained and st.session_state.golden_batch:
            st.subheader("⚙️ Batch Optimization Engine")
            
            # Initialize optimization engine
            if st.session_state.optimization_engine is None:
                st.session_state.optimization_engine = OptimizationEngine(
                    st.session_state.trainer.models,
                    st.session_state.golden_batch,
                    st.session_state.feature_cols
                )
            
            # Input new batch parameters
            st.markdown("### Enter New Batch Parameters")
            
            # Create input fields for key parameters
            col1, col2, col3 = st.columns(3)
            
            with col1:
                default_temp = float(df['Temperature_C'].mean()) if 'Temperature_C' in df.columns else 50.0
                temp = st.number_input(
                    "Temperature (°C)", 
                    min_value=20.0, 
                    max_value=100.0, 
                    value=default_temp,
                    step=0.5
                )
            
            with col2:
                default_pressure = float(df['Pressure_Bar'].mean()) if 'Pressure_Bar' in df.columns else 1.0
                pressure = st.number_input(
                    "Pressure (Bar)", 
                    min_value=0.1, 
                    max_value=5.0, 
                    value=default_pressure,
                    step=0.05
                )
            
            with col3:
                default_speed = float(df['Motor_Speed_RPM'].mean()) if 'Motor_Speed_RPM' in df.columns else 1000.0
                speed = st.number_input(
                    "Motor Speed (RPM)", 
                    min_value=100.0, 
                    max_value=3000.0, 
                    value=default_speed,
                    step=10.0
                )
            
            # Advanced parameters
            with st.expander("Advanced Parameters"):
                col4, col5 = st.columns(2)
                
                with col4:
                    if 'Humidity_Percent' in df.columns:
                        humidity_min = float(df['Humidity_Percent'].min())
                        humidity_max = float(df['Humidity_Percent'].max())
                        humidity_default = float(df['Humidity_Percent'].mean())
                    else:
                        humidity_min, humidity_max, humidity_default = 10.0, 90.0, 50.0
                    
                    humidity = st.number_input(
                        "Humidity (%)", 
                        min_value=humidity_min, 
                        max_value=humidity_max, 
                        value=humidity_default,
                        step=1.0
                    )
                    
                    if 'Flow_Rate_LPM' in df.columns:
                        flow_min = float(df['Flow_Rate_LPM'].min())
                        flow_max = float(df['Flow_Rate_LPM'].max())
                        flow_default = float(df['Flow_Rate_LPM'].mean())
                    else:
                        flow_min, flow_max, flow_default = 0.0, 100.0, 20.0
                    
                    flow_rate = st.number_input(
                        "Flow Rate (LPM)", 
                        min_value=flow_min, 
                        max_value=flow_max, 
                        value=flow_default,
                        step=0.5
                    )
                
                with col5:
                    if 'Compression_Force_kN' in df.columns:
                        force_min = float(df['Compression_Force_kN'].min())
                        force_max = float(df['Compression_Force_kN'].max())
                        force_default = float(df['Compression_Force_kN'].mean())
                    else:
                        force_min, force_max, force_default = 1.0, 50.0, 10.0
                    
                    compression = st.number_input(
                        "Compression Force (kN)", 
                        min_value=force_min, 
                        max_value=force_max, 
                        value=force_default,
                        step=0.5
                    )
                    
                    if 'Vibration_mm_s' in df.columns:
                        vib_min = float(df['Vibration_mm_s'].min())
                        vib_max = float(df['Vibration_mm_s'].max())
                        vib_default = float(df['Vibration_mm_s'].mean())
                    else:
                        vib_min, vib_max, vib_default = 0.1, 5.0, 0.5
                    
                    vibration = st.number_input(
                        "Vibration (mm/s)", 
                        min_value=vib_min, 
                        max_value=vib_max, 
                        value=vib_default,
                        step=0.1
                    )
            
            if st.button("🔮 Run Optimization", use_container_width=True):
                current_params = {}
                
                # Add all parameters that exist in feature_cols
                if 'Temperature_C' in st.session_state.feature_cols:
                    current_params['Temperature_C'] = temp
                if 'Pressure_Bar' in st.session_state.feature_cols:
                    current_params['Pressure_Bar'] = pressure
                if 'Motor_Speed_RPM' in st.session_state.feature_cols:
                    current_params['Motor_Speed_RPM'] = speed
                if 'Humidity_Percent' in st.session_state.feature_cols:
                    current_params['Humidity_Percent'] = humidity
                if 'Flow_Rate_LPM' in st.session_state.feature_cols:
                    current_params['Flow_Rate_LPM'] = flow_rate
                if 'Compression_Force_kN' in st.session_state.feature_cols:
                    current_params['Compression_Force_kN'] = compression
                if 'Vibration_mm_s' in st.session_state.feature_cols:
                    current_params['Vibration_mm_s'] = vibration
                
                with st.spinner("Running multi-objective optimization..."):
                    result = st.session_state.optimization_engine.generate_recommendations(current_params)
                    st.session_state.optimization_result = result
                    st.session_state.current_params = current_params
            
            if 'optimization_result' in st.session_state:
                result = st.session_state.optimization_result
                
                st.markdown("---")
                
                # ============================================
                # 1️⃣ DEVIATION ALERT SYSTEM (FIXED VERSION)
                # ============================================
                if result.get('deviations') and len(result['deviations']) > 0:
                    st.subheader("🚨 Deviation Alert System")
                    
                    # Count by severity
                    critical_count = sum(1 for d in result['deviations'] if d['severity'] == 'CRITICAL')
                    high_count = sum(1 for d in result['deviations'] if d['severity'] == 'HIGH')
                    
                    if critical_count > 0:
                        st.error(f"⚠️ {critical_count} CRITICAL deviations detected!")
                    elif high_count > 0:
                        st.warning(f"⚠️ {high_count} HIGH deviations detected!")
                    
                    # Display each deviation using native Streamlit components
                    for deviation in result['deviations']:
                        
                        # Use appropriate Streamlit container based on severity
                        if deviation['severity'] == 'CRITICAL':
                            with st.container():
                                st.error(f"**{deviation['icon']} CRITICAL DEVIATION**  \n"
                                        f"**{deviation['parameter']}** is {deviation['deviation_percentage']:.1f}% {deviation['direction']} than Golden Batch  \n"
                                        f"Current: {deviation['current']:.2f} | Golden: {deviation['golden']:.2f}")
                        
                        elif deviation['severity'] == 'HIGH':
                            with st.container():
                                st.warning(f"**{deviation['icon']} HIGH DEVIATION**  \n"
                                        f"**{deviation['parameter']}** is {deviation['deviation_percentage']:.1f}% {deviation['direction']} than Golden Batch  \n"
                                        f"Current: {deviation['current']:.2f} | Golden: {deviation['golden']:.2f}")
                        
                        elif deviation['severity'] == 'MODERATE':
                            with st.container():
                                st.info(f"**{deviation['icon']} MODERATE DEVIATION**  \n"
                                    f"**{deviation['parameter']}** is {deviation['deviation_percentage']:.1f}% {deviation['direction']} than Golden Batch  \n"
                                    f"Current: {deviation['current']:.2f} | Golden: {deviation['golden']:.2f}")
                        
                        else:  # LOW
                            with st.container():
                                st.info(f"**{deviation['icon']} LOW DEVIATION**  \n"
                                    f"**{deviation['parameter']}** is {deviation['deviation_percentage']:.1f}% {deviation['direction']} than Golden Batch  \n"
                                    f"Current: {deviation['current']:.2f} | Golden: {deviation['golden']:.2f}")
                        
                        # Show predicted impact
                        if deviation.get('impact'):
                            impact_text = []
                            for metric, value in deviation['impact'].items():
                                if abs(value) > 0.1:
                                    direction = "increase" if value > 0 else "decrease"
                                    impact_text.append(f"{metric} may {direction} by {abs(value):.1f}")
                            
                            if impact_text:
                                st.caption("📊 " + ", ".join(impact_text))
                        
                        # Show corrective action
                        if deviation['severity'] in ['CRITICAL', 'HIGH']:
                            if deviation['direction'] == 'higher':
                                st.markdown(f"✅ **Recommended Action:** Decrease {deviation['parameter']}")
                            else:
                                st.markdown(f"✅ **Recommended Action:** Increase {deviation['parameter']}")
                        
                        st.markdown("---")
                else:
                    st.success("✅ No significant deviations detected from Golden Batch")
                
                # ============================================
                # 2️⃣ MULTI-OBJECTIVE OPTIMIZATION RESULTS
                # ============================================
                st.subheader("🎯 Multi-Objective Optimization Results")
                
                opt_result = result.get('optimization_result', {})
                
                if opt_result:
                    # Show optimization targets
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.info("🎯 **Target 1**\nMaximize Hardness\n(40% weight)")
                    with col2:
                        st.info("🎯 **Target 2**\nMinimize Friability\n(35% weight)")
                    with col3:
                        st.info("🎯 **Target 3**\nOptimize Disintegration\n(25% weight)")
                    
                    # Current vs Optimal comparison
                    st.markdown("### 📊 Current vs Optimal Configuration")
                    
                    # Parameter comparison
                    param_df = pd.DataFrame({
                        'Parameter': list(opt_result.get('optimal_parameters', {}).keys()),
                        'Current': [result['current_parameters'].get(p, 0) for p in opt_result.get('optimal_parameters', {}).keys()],
                        'Optimal': list(opt_result.get('optimal_parameters', {}).values())
                    })
                    
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        st.markdown("**Parameter Changes:**")
                        for _, row in param_df.iterrows():
                            diff = row['Optimal'] - row['Current']
                            if abs(diff) > 0.01:
                                arrow = "↑" if diff > 0 else "↓"
                                color = "green" if diff > 0 else "red"
                                st.markdown(f"- {row['Parameter']}: {row['Current']:.1f} → **{row['Optimal']:.1f}** <span style='color:{color}'>{arrow} {abs(diff):.1f}</span>", unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown("**Predicted Improvements:**")
                        improvements = opt_result.get('improvements', {})
                        for metric, imp in improvements.items():
                            if abs(imp) > 0.1:
                                color = "green" if imp > 0 else "red"
                                st.markdown(f"- {metric}: <span style='color:{color}'>{imp:+.1f}%</span>", unsafe_allow_html=True)
                    
                    # Visual comparison
                    st.markdown("### 📈 Performance Comparison")
                    
                    metrics = ['Hardness', 'Friability', 'Disintegration_Time']
                    current_vals = [opt_result['current_prediction'].get(m, 0) for m in metrics]
                    optimal_vals = [opt_result['optimal_prediction'].get(m, 0) for m in metrics]
                    
                    # Normalize for radar chart
                    max_vals = [max(c, o) for c, o in zip(current_vals, optimal_vals)]
                    current_norm = [c/m if m>0 else 0 for c, m in zip(current_vals, max_vals)]
                    optimal_norm = [o/m if m>0 else 0 for o, m in zip(optimal_vals, max_vals)]
                    
                    fig = go.Figure()
                    
                    fig.add_trace(go.Scatterpolar(
                        r=current_norm + [current_norm[0]],
                        theta=metrics + [metrics[0]],
                        fill='toself',
                        name='Current',
                        line_color='blue'
                    ))
                    
                    fig.add_trace(go.Scatterpolar(
                        r=optimal_norm + [optimal_norm[0]],
                        theta=metrics + [metrics[0]],
                        fill='toself',
                        name='Optimal',
                        line_color='green'
                    ))
                    
                    fig.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                        showlegend=True,
                        height=400
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                # ============================================
                # 3️⃣ RECOMMENDED ADJUSTMENTS
                # ============================================
                st.subheader("🔧 Recommended Adjustments")
                
                if result['recommended_adjustments']:
                    for adj in result['recommended_adjustments']:
                        with st.container():
                            col1, col2, col3, col4 = st.columns([2, 1, 2, 2])
                            
                            with col1:
                                param_display = adj['parameter'].replace('_', ' ')
                                st.write(f"**{param_display}**")
                            
                            with col2:
                                color = "green" if adj['action'] == "Increase" else "red"
                                st.markdown(f"**:{color}[{adj['action']}]**")
                            
                            with col3:
                                if 'Temperature' in adj['parameter']:
                                    st.write(f"by {adj['amount']:.1f}°C ({adj['amount_pct']:.1f}%)")
                                elif 'Pressure' in adj['parameter']:
                                    st.write(f"by {adj['amount']:.2f} Bar ({adj['amount_pct']:.1f}%)")
                                elif 'Speed' in adj['parameter']:
                                    st.write(f"by {adj['amount']:.0f} RPM ({adj['amount_pct']:.1f}%)")
                                else:
                                    st.write(f"by {adj['amount']:.2f} ({adj['amount_pct']:.1f}%)")
                            
                            with col4:
                                if 'Temperature' in adj['parameter']:
                                    st.write(f"Target: {adj['to']:.1f}°C")
                                elif 'Pressure' in adj['parameter']:
                                    st.write(f"Target: {adj['to']:.2f} Bar")
                                elif 'Speed' in adj['parameter']:
                                    st.write(f"Target: {adj['to']:.0f} RPM")
                                else:
                                    st.write(f"Target: {adj['to']:.2f}")
                            
                            st.markdown("---")
                else:
                    st.success("✅ Parameters already optimal!")
                
                # ============================================
                # 4️⃣ ENERGY SAVINGS ESTIMATE
                # ============================================
                if result.get('energy_savings_estimate'):
                    st.subheader("⚡ Energy Savings Estimate")
                    
                    savings = result['energy_savings_estimate']
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "Current Energy",
                            f"{savings['current_energy']:.1f} kWh"
                        )
                    
                    with col2:
                        st.metric(
                            "Optimal Energy",
                            f"{savings['optimal_energy']:.1f} kWh"
                        )
                    
                    with col3:
                        st.metric(
                            "Potential Savings",
                            f"{savings['energy_saved']:.1f} kWh ({savings['savings_percentage']:.1f}%)"
                        )
                    
                    st.info(f"💰 Estimated cost savings: ${savings['estimated_cost_savings']:.2f} per batch")
        else:
            if not st.session_state.models_trained:
                st.warning("Please train models first in the 'Model Training' tab")
            elif not st.session_state.golden_batch:
                st.warning("Please find golden batch first in the 'Golden Batch' tab")  
                

    with tab5:
        st.subheader("📊 Manufacturing Analytics Dashboard")
        
        # Quality metrics distribution
        st.markdown("### Quality Metrics Distribution")
        
        target_cols_available = [col for col in st.session_state.target_cols if col in df.columns]
        if target_cols_available:
            fig = px.box(
                df,
                y=target_cols_available[:4],  # Show first 4
                title="Quality Metrics Distribution",
                points="all"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Correlation heatmap
        st.markdown("### Parameter Correlation Matrix")
        
        numeric_cols = st.session_state.feature_cols[:8] + st.session_state.target_cols[:4]
        numeric_cols = [col for col in numeric_cols if col in df.columns and df[col].dtype in ['int64', 'float64']]
        
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            
            fig = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                color_continuous_scale='RdBu_r',
                title="Correlation Matrix of Process Parameters and Quality Metrics",
                width=800,
                height=600
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature relationships in two columns
        st.markdown("### Key Relationships")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if 'Temperature_C' in df.columns and 'Hardness' in df.columns:
                fig = px.scatter(
                    df,
                    x='Temperature_C',
                    y='Hardness',
                    color='Phase' if 'Phase' in df.columns else None,
                    size='Pressure_Bar' if 'Pressure_Bar' in df.columns else None,
                    hover_data=['Batch_ID'],
                    title="Temperature vs Hardness (bubble size = Pressure)",
                    trendline="ols"
                )
                st.plotly_chart(fig, use_container_width=True)
            elif 'Temperature_C' in df.columns and 'Friability' in df.columns:
                fig = px.scatter(
                    df,
                    x='Temperature_C',
                    y='Friability',
                    color='Phase' if 'Phase' in df.columns else None,
                    title="Temperature vs Friability",
                    trendline="ols"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if 'Motor_Speed_RPM' in df.columns and 'Friability' in df.columns:
                fig = px.scatter(
                    df,
                    x='Motor_Speed_RPM',
                    y='Friability',
                    color='Phase' if 'Phase' in df.columns else None,
                    size='Temperature_C' if 'Temperature_C' in df.columns else None,
                    hover_data=['Batch_ID'],
                    title="Motor Speed vs Friability (bubble size = Temperature)",
                    trendline="ols"
                )
                st.plotly_chart(fig, use_container_width=True)
            elif 'Pressure_Bar' in df.columns and 'Hardness' in df.columns:
                fig = px.scatter(
                    df,
                    x='Pressure_Bar',
                    y='Hardness',
                    color='Phase' if 'Phase' in df.columns else None,
                    title="Pressure vs Hardness",
                    trendline="ols"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Additional charts in expander
        with st.expander("View More Visualizations"):
            st.markdown("### Parameter Distributions by Phase")
            
            if 'Phase' in df.columns:
                for col in st.session_state.feature_cols[:3]:
                    fig = px.violin(
                        df,
                        x='Phase',
                        y=col,
                        box=True,
                        points="all",
                        title=f"{col} Distribution by Phase"
                    )
                    st.plotly_chart(fig, use_container_width=True)

    with tab6:
        if st.session_state.models_trained and st.session_state.golden_batch:
            st.subheader("🚨 Interactive Failure Prediction")
            
            # Initialize failure predictor
            if 'failure_predictor' not in st.session_state:
                st.session_state.failure_predictor = FailurePredictor(
                    st.session_state.trainer.models,
                    st.session_state.golden_batch,
                    st.session_state.feature_cols,
                    st.session_state.merged_df
                )
            
            # Create tabs within the failure prediction page
            pred_tab1, pred_tab2, pred_tab3 = st.tabs([
                "🔧 Custom Parameters",
                "⚙️ Risk Settings",
                "📊 Analysis Results"
            ])
            
            with pred_tab1:
                st.markdown("### Set Custom Operating Parameters")
                st.caption("Adjust these parameters to see how they affect failure risk")
                
                # Create two columns for parameter inputs
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**🌡️ Process Parameters**")
                    temp = st.slider("Temperature (°C)", 20.0, 100.0, 45.0, key="fail_temp")
                    pressure = st.slider("Pressure (Bar)", 0.1, 3.0, 0.8, key="fail_pressure")
                    humidity = st.slider("Humidity (%)", 10.0, 90.0, 30.0, key="fail_humidity")
                    speed = st.slider("Motor Speed (RPM)", 400.0, 3000.0, 800.0, key="fail_speed")
                    force = st.slider("Compression Force (kN)", 1.0, 50.0, 12.0, key="fail_force")
                    flow_rate = st.slider("Flow Rate (LPM)", 0.0, 100.0, 20.0, key="fail_flow")
                    power = st.slider("Power Consumption (kW)", 0.5, 10.0, 2.5, key="fail_power")
                    vibration = st.slider("Vibration (mm/s)", 0.0, 3.0, 0.2, key="fail_vibration")
                
                with col2:
                    st.markdown("**📦 Production Parameters**")
                    gran_time = st.slider("Granulation Time (min)", 5.0, 30.0, 15.0, key="fail_gran_time")
                    binder = st.slider("Binder Amount (%)", 5.0, 15.0, 8.5, key="fail_binder")
                    drying_temp = st.slider("Drying Temp (°C)", 40.0, 80.0, 60.0, key="fail_drying_temp")
                    drying_time = st.slider("Drying Time (min)", 30.0, 120.0, 60.0, key="fail_drying_time")
                    comp_force_prod = st.slider("Production Compression Force (kN)", 5.0, 30.0, 15.0, key="fail_comp_force")
                    machine_speed = st.slider("Production Machine Speed (RPM)", 100.0, 500.0, 250.0, key="fail_machine_speed")
                    lubricant = st.slider("Lubricant Concentration (%)", 0.1, 2.0, 0.8, key="fail_lubricant")
                    moisture = st.slider("Moisture Content (%)", 1.0, 5.0, 2.5, key="fail_moisture")
                
                # Operation time selector
                st.markdown("### ⏱️ Operation Timeline")
                col1, col2 = st.columns(2)
                with col1:
                    hours = st.slider("Prediction Window (hours)", 24, 720, 168, step=24)
                with col2:
                    st.metric("Analysis Date", datetime.now().strftime("%Y-%m-%d"))
                    st.metric("Prediction End", (datetime.now() + timedelta(hours=hours)).strftime("%Y-%m-%d"))
                
                # Save current parameters button
                if st.button("💾 Use These Parameters", use_container_width=True):
                    current_params = {
                        'Temperature_C': temp, 'Pressure_Bar': pressure, 'Humidity_Percent': humidity,
                        'Motor_Speed_RPM': speed, 'Compression_Force_kN': force, 'Flow_Rate_LPM': flow_rate,
                        'Power_Consumption_kW': power, 'Vibration_mm_s': vibration,
                        'Granulation_Time': gran_time, 'Binder_Amount': binder, 'Drying_Temp': drying_temp,
                        'Drying_Time': drying_time, 'Compression_Force': comp_force_prod,
                        'Machine_Speed': machine_speed, 'Lubricant_Conc': lubricant, 'Moisture_Content': moisture
                    }
                    st.session_state.failure_params = current_params
                    st.session_state.failure_hours = hours
                    st.success("✅ Parameters saved! Go to Analysis Results tab to see predictions.")
            
            with pred_tab2:
                st.markdown("### ⚙️ Risk Threshold Settings")
                st.caption("Customize what constitutes normal, warning, and critical levels")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**🎯 Risk Level Multipliers**")
                    critical_mult = st.slider("Critical Threshold Multiplier", 0.5, 2.0, 1.0, 0.1)
                    warning_mult = st.slider("Warning Threshold Multiplier", 0.3, 1.5, 0.8, 0.1)
                    caution_mult = st.slider("Caution Threshold Multiplier", 0.2, 1.0, 0.6, 0.1)
                    
                    if st.button("🔄 Apply Risk Settings"):
                        st.session_state.failure_predictor.set_risk_levels(critical_mult, warning_mult, caution_mult)
                        st.success("✅ Risk settings updated!")
                
                with col2:
                    st.markdown("**📊 Current Thresholds**")
                    thresholds_df = []
                    for param, values in st.session_state.failure_predictor.thresholds.items():
                        if param in ['Hardness', 'Friability', 'Disintegration_Time']:
                            thresholds_df.append({
                                'Parameter': param,
                                'Normal Range': f"{values['min']}-{values['max']} {values.get('unit', '')}",
                                'Critical': f">{values['critical']} {values.get('unit', '')}"
                            })
                    if thresholds_df:
                        st.dataframe(pd.DataFrame(thresholds_df), use_container_width=True, hide_index=True)
            
            with pred_tab3:
                st.markdown("### 📊 Failure Analysis Results")
                
                if 'failure_params' not in st.session_state:
                    st.info("👈 Go to 'Custom Parameters' tab and set your operating parameters first")
                else:
                    with st.spinner("Analyzing failure patterns..."):
                        predictions = st.session_state.failure_predictor.predict_failure_probability(
                            st.session_state.failure_params, st.session_state.failure_hours
                        )
                    
                    st.markdown("### 🏥 System Health Overview")
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        health = predictions['overall_health']
                        status = "GOOD" if health > 70 else "WARNING" if health > 40 else "CRITICAL"
                        st.metric("Overall Health", f"{health:.1f}%", delta=status, delta_color="off")
                        st.progress(health / 100)
                    
                    with col2:
                        prob = predictions['overall_failure_probability'] * 100
                        st.metric("Failure Probability", f"{prob:.1f}%")
                    
                    with col3:
                        if predictions['time_to_failure_hours']:
                            earliest = min(predictions['time_to_failure_hours'].values())
                            st.metric("Earliest Failure", f"{earliest:.0f} hours")
                    
                    with col4:
                        at_risk = len([p for p, prob in predictions['parameter_failure_probs'].items() if prob > 0.3])
                        st.metric("Parameters at Risk", at_risk)
                    
                    if predictions['warnings']:
                        st.subheader("⚠️ Active Warnings")
                        for warning in predictions['warnings']:
                            if 'CRITICAL' in warning:
                                st.error(warning)
                            elif 'HIGH' in warning:
                                st.warning(warning)
                            else:
                                st.info(warning)
                    else:
                        st.success("✅ No active warnings")
                    
                    # Parameter Health Breakdown
                    st.subheader("📈 Parameter Health Analysis")
                    health_data = []
                    for param, health in predictions['parameter_health'].items():
                        prob = predictions['parameter_failure_probs'].get(param, 0)
                        ttf = predictions['time_to_failure_hours'].get(param, 0)
                        unit = st.session_state.failure_predictor.thresholds.get(param, {}).get('unit', '')
                        status = "🔴 CRITICAL" if health < 30 else "🟡 WARNING" if health < 60 else "🟢 GOOD"
                        
                        health_data.append({
                            'Parameter': param,
                            'Current': f"{predictions['current_quality'].get(param, 0):.2f} {unit}",
                            'Health': f"{health:.1f}%",
                            'Failure Risk': f"{prob*100:.1f}%",
                            'Time to Failure': f"{ttf:.0f} hours" if ttf > 0 else "N/A",
                            'Status': status
                        })
                    
                    if health_data:
                        st.dataframe(pd.DataFrame(health_data), use_container_width=True, hide_index=True)
        else:
            if not st.session_state.models_trained:
                st.warning("Please train models first in the 'Model Training' tab")
            elif not st.session_state.golden_batch:
                st.warning("Please find golden batch first in the 'Golden Batch' tab")

            with tab7:
                st.subheader("🔑 API Management")
                st.markdown("Generate API keys to access the optimization engine programmatically")

                # Check if models are trained
                if not st.session_state.models_trained:
                    st.warning("Please train models first in the 'Model Training' tab")

                else:
                    col1, col2 = st.columns(2)

                    # ---------------- API STATUS ----------------
                    with col1:
                        st.markdown("### 📊 API Status")

                        api_url = st.text_input(
                            "API Server URL",
                            value="http://localhost:8000",
                            key="api_url"
                        )

                        if st.button("🔄 Check API Status"):
                            try:
                                import requests
                                response = requests.get(f"{api_url}/health", timeout=2)

                                if response.status_code == 200:
                                    st.success("✅ API Server is running!")
                                    st.json(response.json())
                                else:
                                    st.error(f"❌ API Server returned status {response.status_code}")

                            except:
                                st.error("❌ Cannot connect to API Server. Make sure it's running on port 8000")
                                st.info("Run: `python manufacturing_api.py` in a separate terminal")

                    # ---------------- QUICK START + KEY GENERATION ----------------
                    with col2:
                        st.markdown("### 📋 Quick Start")

                        st.info("""
            To start the API server:

            python manufacturing_api.py

            Base URL: http://localhost:8000  
            Docs: http://localhost:8000/docs
                        """)

                        st.markdown("---")
                        st.markdown("### 🎫 Generate New API Key")

                        name = st.text_input("Your Name", placeholder="John Doe")
                        email = st.text_input("Email Address", placeholder="john@example.com")

                        tier = st.selectbox(
                            "Select Tier",
                            options=["free", "pro", "enterprise"],
                            help="Free: 100 requests/day | Pro: 10,000 requests/day | Enterprise: 100,000 requests/day"
                        )

                        if st.button("🚀 Generate API Key", use_container_width=True):

                            if name and email:
                                try:
                                    import requests

                                    response = requests.post(
                                        f"{api_url}/api/v1/generate-key",
                                        json={
                                            "name": name,
                                            "email": email,
                                            "tier": tier
                                        }
                                    )

                                    if response.status_code == 200:
                                        key_data = response.json()
                                        st.session_state.generated_key = key_data
                                        st.success("✅ API Key generated successfully!")
                                        st.json(key_data)

                                    else:
                                        st.error(f"❌ Failed to generate key: {response.text}")

                                except Exception as e:
                                    st.error(f"❌ Error: {str(e)}")

                            else:
                                st.warning("Please enter both name and email")

                    # ---------------- TIER FEATURES TABLE ----------------
                    st.markdown("### 📋 Tier Features")

                    features_df = pd.DataFrame({
                        "Feature": ["Requests/Day", "Rate Limit", "Support", "SLA"],
                        "Free": ["100", "Basic", "Community", "None"],
                        "Pro": ["10,000", "Advanced", "Email", "99.5%"],
                        "Enterprise": ["100,000", "Unlimited", "24/7 Priority", "99.9%"]
                    })

                    st.dataframe(features_df, use_container_width=True, hide_index=True)

            # ============================================
            # 8️⃣ REAL-TIME MONITORING TAB
            # ============================================
        with tab8:
            st.subheader("📡 Real-Time Manufacturing Monitor")
            st.markdown("Live sensor monitoring - NO THREADING, instant updates")
            
            # Import and initialize
            from realtime_monitor import RealTimeMonitor, render_dashboard
            
            # Initialize monitor
            if 'rt_monitor' not in st.session_state:
                st.session_state.rt_monitor = RealTimeMonitor()
                st.session_state.rt_monitor.initialize()
            
            monitor = st.session_state.rt_monitor
            
            # ============================================
            # SIDEBAR CONTROLS
            # ============================================
            with st.sidebar:
                st.markdown("---")
                st.markdown("### 📡 Real-Time Controls")
                
                # Parameter inputs
                st.markdown("**Set Base Parameters:**")
                base_temp = st.slider("Base Temperature (°C)", 20.0, 90.0, 45.0, key="rt_temp_base")
                base_pressure = st.slider("Base Pressure (Bar)", 0.1, 3.0, 0.8, key="rt_pressure_base")
                base_speed = st.slider("Base Speed (RPM)", 400, 2000, 800, key="rt_speed_base")
                base_vib = st.slider("Base Vibration (mm/s)", 0.0, 2.0, 0.2, key="rt_vib_base")
                
                # Thresholds
                st.markdown("**Alert Thresholds:**")
                temp_warning = st.slider("Temp Warning °C", 50, 80, 70, key="rt_temp_warn")
                temp_critical = st.slider("Temp Critical °C", 70, 100, 85, key="rt_temp_crit")
                vib_warning = st.slider("Vib Warning mm/s", 0.5, 1.5, 1.0, key="rt_vib_warn")
                vib_critical = st.slider("Vib Critical mm/s", 1.2, 2.5, 1.8, key="rt_vib_crit")
                
                # Update session state with current settings
                st.session_state.base_params = {
                    'Temperature_C': base_temp,
                    'Pressure_Bar': base_pressure,
                    'Motor_Speed_RPM': base_speed,
                    'Vibration_mm_s': base_vib,
                    'Humidity_Percent': 30.0,
                    'Flow_Rate_LPM': 20.0
                }
                
                st.session_state.thresholds = {
                    'Temperature_C': {'max': temp_warning, 'critical': temp_critical},
                    'Pressure_Bar': {'max': 2.0, 'critical': 2.5},
                    'Vibration_mm_s': {'max': vib_warning, 'critical': vib_critical}
                }
                
                # Control buttons
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if st.button("➕ Add", use_container_width=True):
                        monitor.add_reading()
                        st.rerun()
                
                with col2:
                    if st.button("🔄 Auto", use_container_width=True):
                        st.session_state.auto_mode = not st.session_state.get('auto_mode', False)
                        st.rerun()
                
                with col3:
                    if st.button("🗑️ Clear", use_container_width=True):
                        monitor.clear_data()
                        st.rerun()
                
                # Auto mode status
                if st.session_state.get('auto_mode', False):
                    st.info("⏺️ Auto mode ON - Click 'Add' manually or wait for auto-refresh")
                    
                    # Auto-refresh using st.rerun() and time
                    if 'last_auto' not in st.session_state:
                        st.session_state.last_auto = time.time()
                    
                    current_time = time.time()
                    if current_time - st.session_state.last_auto > 3:  # Add every 3 seconds
                        monitor.add_reading()
                        st.session_state.last_auto = current_time
                        st.rerun()
            
            # ============================================
            # MAIN DASHBOARD
            # ============================================
            
            # Render the dashboard
            render_dashboard()
            
            # Manual refresh button
            if not st.session_state.get('auto_mode', False):
                if st.button("🔄 Refresh Dashboard", use_container_width=True):
                    st.rerun()
else:
    st.info("👈 Upload your Excel files in the sidebar and click 'Load & Process Data' to get started")
    
    # Show expected file format
    with st.expander("📋 Expected File Format"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Process Data Excel should contain:**")
            st.code("""
- Batch_ID
- Time_Minutes
- Phase
- Temperature_C
- Pressure_Bar
- Humidity_Percent
- Motor_Speed_RPM
- Compression_Force_kN
- Flow_Rate_LPM
- Power_Consumption_kW
- Vibration_mm_s
            """)
        
        with col2:
            st.markdown("**Production Data Excel should contain:**")
            st.code("""
- Batch_ID
- Granulation_Time
- Binder_Amount
- Drying_Temp
- Drying_Time
- Compression_Force
- Machine_Speed
- Lubricant_Conc
- Moisture_Content
- Tablet_Weight
- Hardness
- Friability
- Disintegration_Time
- Dissolution_Rate
- Content_Uniformity
            """)

            