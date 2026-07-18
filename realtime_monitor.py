# realtime_monitor.py - NO THREADING VERSION
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import time

class RealTimeMonitor:
    """Real-time monitor WITHOUT threading - uses session state only"""
    
    def __init__(self):
        self.max_history = 30
        
    def initialize(self):
        """Initialize session state variables"""
        if 'sensor_data' not in st.session_state:
            st.session_state.sensor_data = []
        if 'alerts' not in st.session_state:
            st.session_state.alerts = []
        if 'monitoring_active' not in st.session_state:
            st.session_state.monitoring_active = False
        if 'base_params' not in st.session_state:
            st.session_state.base_params = {}
        if 'thresholds' not in st.session_state:
            st.session_state.thresholds = {}
    
    def generate_reading(self):
        """Generate a single sensor reading based on current base params"""
        if not st.session_state.base_params:
            return None
        
        reading = {}
        for param, base_val in st.session_state.base_params.items():
            # Add realistic noise (±5%)
            noise = np.random.randn() * base_val * 0.02
            reading[param] = base_val + noise
        
        reading['timestamp'] = datetime.now()
        return reading
    
    def check_anomalies(self, reading):
        """Check if reading exceeds thresholds"""
        if not st.session_state.thresholds:
            return []
        
        anomalies = []
        critical_params = ['Temperature_C', 'Pressure_Bar', 'Vibration_mm_s']
        
        for param in critical_params:
            if param in reading and param in st.session_state.thresholds:
                value = reading[param]
                thresh = st.session_state.thresholds[param]
                
                if value > thresh.get('critical', float('inf')):
                    anomalies.append({
                        'parameter': param,
                        'severity': 'CRITICAL',
                        'message': f"{param}: {value:.1f} > {thresh['critical']:.1f}"
                    })
                elif value > thresh.get('max', float('inf')):
                    anomalies.append({
                        'parameter': param,
                        'severity': 'WARNING',
                        'message': f"{param}: {value:.1f} > {thresh['max']:.1f}"
                    })
        
        return anomalies
    
    def add_reading(self):
        """Generate and add a new reading"""
        reading = self.generate_reading()
        if not reading:
            return None
        
        anomalies = self.check_anomalies(reading)
        
        # Add to history
        st.session_state.sensor_data.append(reading)
        if len(st.session_state.sensor_data) > self.max_history:
            st.session_state.sensor_data.pop(0)
        
        # Add alerts
        for a in anomalies:
            st.session_state.alerts.append(a)
        if len(st.session_state.alerts) > 20:
            st.session_state.alerts = st.session_state.alerts[-20:]
        
        return reading, anomalies
    
    def clear_data(self):
        """Clear all data"""
        st.session_state.sensor_data = []
        st.session_state.alerts = []
        st.session_state.monitoring_active = False

def render_dashboard():
    """Render the monitoring dashboard using session state data"""
    
    if not st.session_state.sensor_data:
        st.info("No sensor data yet. Click 'Add Reading' or enable Auto mode.")
        return
    
    # Get latest reading
    latest = st.session_state.sensor_data[-1]
    df = pd.DataFrame(st.session_state.sensor_data)
    
    # ============================================
    # LIVE METRICS (using st.metric - fastest)
    # ============================================
    st.subheader("📊 Live Readings")
    
    cols = st.columns(4)
    
    with cols[0]:
        temp = latest.get('Temperature_C', 0)
        temp_thresh = st.session_state.thresholds.get('Temperature_C', {})
        delta = "Normal"
        if temp > temp_thresh.get('critical', 90):
            delta = "🔴 CRITICAL"
        elif temp > temp_thresh.get('max', 80):
            delta = "⚠️ WARNING"
        st.metric("🌡️ Temperature", f"{temp:.1f}°C", delta=delta)
    
    with cols[1]:
        press = latest.get('Pressure_Bar', 0)
        press_thresh = st.session_state.thresholds.get('Pressure_Bar', {})
        delta = "Normal"
        if press > press_thresh.get('critical', 2.5):
            delta = "🔴 CRITICAL"
        elif press > press_thresh.get('max', 2.0):
            delta = "⚠️ WARNING"
        st.metric("⚡ Pressure", f"{press:.2f} Bar", delta=delta)
    
    with cols[2]:
        vib = latest.get('Vibration_mm_s', 0)
        vib_thresh = st.session_state.thresholds.get('Vibration_mm_s', {})
        delta = "Normal"
        if vib > vib_thresh.get('critical', 1.8):
            delta = "🔴 CRITICAL"
        elif vib > vib_thresh.get('max', 1.2):
            delta = "⚠️ WARNING"
        st.metric("📳 Vibration", f"{vib:.2f} mm/s", delta=delta)
    
    with cols[3]:
        # Calculate health score
        health = 100
        if temp > temp_thresh.get('max', 80):
            health -= 20
        if temp > temp_thresh.get('critical', 90):
            health -= 30
        if press > press_thresh.get('max', 2.0):
            health -= 20
        if press > press_thresh.get('critical', 2.5):
            health -= 30
        if vib > vib_thresh.get('max', 1.2):
            health -= 20
        if vib > vib_thresh.get('critical', 1.8):
            health -= 30
        health = max(0, health)
        
        health_delta = "Good" if health > 70 else "Warning" if health > 40 else "Critical"
        st.metric("🏥 Health", f"{health}%", delta=health_delta)
    
    # ============================================
    # TREND CHARTS
    # ============================================
    st.subheader("📈 30-Reading History")
    
    if len(df) > 1:
        chart_data = pd.DataFrame({
            'Temperature': df['Temperature_C'].values,
            'Pressure': df['Pressure_Bar'].values,
            'Vibration': df['Vibration_mm_s'].values
        })
        st.line_chart(chart_data, height=300)
    
    # ============================================
    # ALERTS
    # ============================================
    st.subheader("🚨 Active Alerts")
    
    if st.session_state.alerts:
        for alert in st.session_state.alerts[-5:]:  # Show last 5
            if alert['severity'] == 'CRITICAL':
                st.error(f"🔴 {alert['message']}")
            else:
                st.warning(f"⚠️ {alert['message']}")
    else:
        st.success("✅ No active alerts")
    
    # ============================================
    # STATS
    # ============================================
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Readings", len(st.session_state.sensor_data))
    with col2:
        st.metric("Active Alerts", len(st.session_state.alerts))
    with col3:
        st.metric("Last Update", latest['timestamp'].strftime("%H:%M:%S"))