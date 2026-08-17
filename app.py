import os
import pandas as pd
import numpy as np
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import datetime
import time

# Page Configuration
st.set_page_config(
    page_title="Industrial Equipment Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Styling
st.markdown("""
<style>
    /* Global styles */
    .main {
        background-color: #F8F9FA;
        color: #212529;
    }
    
    /* Header styling */
    .main-title {
        font-family: 'Outfit', 'Segoe UI', sans-serif;
        font-weight: 700;
        font-size: 2.8rem;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    
    .main-subtitle {
        font-family: 'Outfit', 'Segoe UI', sans-serif;
        font-weight: 400;
        font-size: 1.25rem;
        color: #4B5563;
        margin-bottom: 2rem;
    }
    
    /* Card styling */
    .metric-card {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        border: 1px solid #E5E7EB;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
    }
    
    .metric-title {
        font-size: 0.9rem;
        color: #6B7280;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        font-size: 1.8rem;
        color: #111827;
        font-weight: 700;
    }
    
    /* Result styling */
    .result-normal {
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    
    .result-failure {
        background-color: #FEF2F2;
        border: 1px solid #FCA5A5;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    
    .result-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .rec-box {
        background-color: #F3F4F6;
        border-left: 5px solid #3B82F6;
        padding: 1rem;
        border-radius: 4px;
        margin-top: 1rem;
    }
    
    /* Status Labels */
    .status-normal {
        background-color: #10B981;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-weight: bold;
        display: inline-block;
    }
    
    .status-warning {
        background-color: #F59E0B;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-weight: bold;
        display: inline-block;
    }
    
    .status-critical {
        background-color: #EF4444;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-weight: bold;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SESSION STATE SETUP -----------------
if 'monitoring_active' not in st.session_state:
    st.session_state.monitoring_active = False

if 'sensor_history' not in st.session_state:
    st.session_state.sensor_history = {
        'Air temperature [K]': [],
        'Process temperature [K]': [],
        'Rotational speed [rpm]': [],
        'Torque [Nm]': [],
        'Tool wear [min]': [],
        'Timestamp': [],
        'Failure Probability': [],
        'Health Score': []
    }

if 'current_sensors' not in st.session_state:
    st.session_state.current_sensors = {
        'Type': 'L',
        'Air temperature [K]': 300.0,
        'Process temperature [K]': 310.0,
        'Rotational speed [rpm]': 1500,
        'Torque [Nm]': 40.0,
        'Tool wear [min]': 0.0
    }

if 'history_log' not in st.session_state:
    st.session_state.history_log = []

# ----------------- CACHED HELPERS -----------------
@st.cache_data
def get_dataset_stats(dataset_path="dataset/ai4i2020.csv"):
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
        total = len(df)
        failures = int(df['Machine failure'].sum())
        normal = total - failures
        failure_rate = (failures / total) * 100
        return total, normal, failures, failure_rate, df
    return None

stats = get_dataset_stats()

@st.cache_resource
def load_model_pipeline(model_path="models/failure_model.pkl"):
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            st.error(f"Error loading the trained pipeline: {e}")
            return None
    return None

pipeline = load_model_pipeline()

def get_selected_model_name():
    info_path = "models/selected_model_info.txt"
    if os.path.exists(info_path):
        with open(info_path, "r") as f:
            return f.read().strip()
    return "Random Forest"

selected_model_name = get_selected_model_name()

@st.cache_data
def get_model_metrics(results_path="reports/model_results.csv"):
    if os.path.exists(results_path):
        return pd.read_csv(results_path)
    return None

model_metrics_df = get_model_metrics()

# ----------------- ALERTS & INGESTION LOGIC -----------------
LOW_RISK_THRESHOLD = 0.30     # Under 30% -> Low Risk
MEDIUM_RISK_THRESHOLD = 0.70  # 30% to 70% -> Medium Risk, Over 70% -> High Risk

def update_simulated_sensors(mode="Normal Operation"):
    current = st.session_state.current_sensors
    
    if mode == "Normal Operation":
        air_change = np.random.uniform(-0.15, 0.15)
        new_air = np.clip(current['Air temperature [K]'] + air_change, 298.0, 302.0)
        
        process_change = np.random.uniform(-0.1, 0.1)
        new_process = np.clip(current['Process temperature [K]'] + process_change, new_air + 9.5, new_air + 10.5)
        
        wear_increment = np.random.uniform(0.2, 0.6)
        new_wear = current['Tool wear [min]'] + wear_increment
        if new_wear > 200: # Reset wear representing tool replacement
            new_wear = 0.0
            
        torque_change = np.random.uniform(-1.5, 1.5)
        new_torque = np.clip(current['Torque [Nm]'] + torque_change, 35.0, 45.0)
        
        base_speed = 60000 / new_torque
        new_speed = np.clip(base_speed + np.random.normal(0, 20), 1300, 1700)
        
    elif mode == "High Temperature Anomaly":
        air_change = np.random.uniform(0.1, 0.3)
        new_air = np.clip(current['Air temperature [K]'] + air_change, 295.0, 308.0)
        
        process_change = np.random.uniform(0.2, 0.5)
        new_process = np.clip(current['Process temperature [K]'] + process_change, 305.0, 316.0)
        
        wear_increment = np.random.uniform(0.2, 0.5)
        new_wear = current['Tool wear [min]'] + wear_increment
        new_torque = np.clip(current['Torque [Nm]'] + np.random.uniform(-1, 1), 35.0, 45.0)
        new_speed = np.clip(60000 / new_torque + np.random.normal(0, 20), 1300, 1700)
        
    elif mode == "High Load Anomaly":
        new_air = np.clip(current['Air temperature [K]'] + np.random.uniform(-0.1, 0.1), 298.0, 302.0)
        new_process = np.clip(current['Process temperature [K]'] + np.random.uniform(-0.1, 0.1), new_air + 9.5, new_air + 10.5)
        
        wear_increment = np.random.uniform(0.2, 0.5)
        new_wear = current['Tool wear [min]'] + wear_increment
        
        torque_change = np.random.uniform(1.0, 4.0)
        new_torque = np.clip(current['Torque [Nm]'] + torque_change, 35.0, 78.0)
        
        base_speed = 60000 / new_torque
        new_speed = np.clip(base_speed - np.random.uniform(10, 50), 1000, 1600)
        
    elif mode == "Tool Depletion Anomaly":
        new_air = np.clip(current['Air temperature [K]'] + np.random.uniform(-0.1, 0.1), 298.0, 302.0)
        new_process = np.clip(current['Process temperature [K]'] + np.random.uniform(-0.1, 0.1), new_air + 9.5, new_air + 10.5)
        
        wear_increment = np.random.uniform(6.0, 14.0)
        new_wear = np.clip(current['Tool wear [min]'] + wear_increment, 0.0, 260.0)
        
        new_torque = np.clip(current['Torque [Nm]'] + np.random.uniform(-1, 1), 35.0, 45.0)
        new_speed = np.clip(60000 / new_torque + np.random.normal(0, 20), 1300, 1700)

    st.session_state.current_sensors = {
        'Type': current['Type'],
        'Air temperature [K]': round(new_air, 2),
        'Process temperature [K]': round(new_process, 2),
        'Rotational speed [rpm]': int(new_speed),
        'Torque [Nm]': round(new_torque, 2),
        'Tool wear [min]': round(new_wear, 2)
    }

def calculate_health_and_prediction():
    current = st.session_state.current_sensors
    input_df = pd.DataFrame([current])
    
    # ML model prediction
    prediction = pipeline.predict(input_df)[0]
    prob = pipeline.predict_proba(input_df)[0][1]
    
    # Machine Health Score logic
    prob_deduction = prob * 60.0
    penalties = 0.0
    
    # Tool wear deduction
    if current['Tool wear [min]'] > 200:
        penalties += min(15.0, (current['Tool wear [min]'] - 200) * 0.3)
        
    # Heat dissipation deduction
    temp_diff = current['Process temperature [K]'] - current['Air temperature [K]']
    if temp_diff < 8.6:
        penalties += min(15.0, (8.6 - temp_diff) * 5.0)
        
    # Over-temperature deduction
    if current['Process temperature [K]'] > 311.0:
        penalties += min(10.0, (current['Process temperature [K]'] - 311.0) * 2.0)
        
    # High load deduction
    if current['Torque [Nm]'] > 60.0:
        penalties += min(10.0, (current['Torque [Nm]'] - 60.0) * 0.5)
    elif current['Torque [Nm]'] < 20.0:
        penalties += min(10.0, (20.0 - current['Torque [Nm]']) * 0.5)
        
    health_score = max(0.0, min(100.0, 100.0 - prob_deduction - penalties))
    health_score = round(health_score, 1)
    
    # ML Status and Risk Level based on thresholds
    if prob < LOW_RISK_THRESHOLD:
        risk_level = "LOW RISK"
        ml_status = "Normal"
    elif prob < MEDIUM_RISK_THRESHOLD:
        risk_level = "MEDIUM RISK"
        ml_status = "Warning"
    else:
        risk_level = "HIGH RISK"
        ml_status = "Critical"
        
    # Operational alerts
    temp_violation = (current['Process temperature [K]'] > 311.0) or \
                     (current['Air temperature [K]'] > 304.0) or \
                     (temp_diff < 8.6)
                     
    load_violation = (current['Torque [Nm]'] > 60.0) or \
                     (current['Rotational speed [rpm]'] > 2500) or \
                     (current['Rotational speed [rpm]'] < 1100)
                     
    tool_violation = current['Tool wear [min]'] > 200.0
    
    violations = []
    if temp_violation:
        violations.append("TEMP")
    if load_violation:
        violations.append("LOAD")
    if tool_violation:
        violations.append("TOOL")
        
    num_violations = len(violations)
    
    if num_violations == 0:
        op_alert = "NORMAL"
        op_status = "Normal"
        op_msg = "✅ NO SENSOR SAFETY VIOLATIONS"
    elif num_violations >= 2:
        op_alert = "CRITICAL MACHINE CONDITION"
        op_status = "Critical"
        op_msg = "🚨 CRITICAL MACHINE CONDITION: MULTIPLE SAFETY THRESHOLDS EXCEEDED"
    else:
        if temp_violation:
            op_alert = "HIGH TEMPERATURE WARNING"
            op_status = "Warning"
            op_msg = "⚠️ HIGH TEMPERATURE WARNING: PROCESS HEAT OR THERMAL GRADIENT OUT OF BOUNDS"
        elif load_violation:
            op_alert = "HIGH LOAD WARNING"
            op_status = "Warning"
            op_msg = "⚠️ HIGH LOAD WARNING: SPINDLE TORQUE OR ROTATIONAL SPEED OUT OF BOUNDS"
        else:
            op_alert = "TOOL WEAR WARNING"
            op_status = "Warning"
            op_msg = "⚠️ TOOL WEAR WARNING: TOOL USAGE ACCUMULATION EXCEEDS SAFE ENVELOPE"
            
    # Combined status (worst case of ML and operational alerts)
    status_hierarchy = {"Normal": 0, "Warning": 1, "Critical": 2}
    combined_val = max(status_hierarchy[ml_status], status_hierarchy[op_status])
    
    if combined_val == 0:
        combined_status = "Normal"
    elif combined_val == 1:
        combined_status = "Warning"
    else:
        combined_status = "Critical"
        
    return prediction, prob, health_score, risk_level, ml_status, op_alert, op_status, op_msg, combined_status

def get_recommendation_string_for_log():
    current = st.session_state.current_sensors
    _, _, _, _, _, _, _, _, combined_status = calculate_health_and_prediction()
    
    recs = []
    if current['Tool wear [min]'] > 200:
        recs.append("Replace Tooling")
    if current['Torque [Nm]'] > 60:
        recs.append("Reduce Spindle Load")
    if current['Rotational speed [rpm]'] > 2500:
        recs.append("Decrease Spindle Speed")
    if (current['Process temperature [K]'] - current['Air temperature [K]']) < 8.6:
        recs.append("Inspect Cooling System")
    if current['Process temperature [K]'] > 311:
        recs.append("Schedule Cool Down")
        
    if not recs and combined_status == "Normal":
        return "Continue Normal Operation"
    elif not recs:
        return "Perform Visual Inspection"
    else:
        return "; ".join(recs)

def record_monitoring_tick(prob, health_score, risk_level, combined_status):
    current = st.session_state.current_sensors
    history = st.session_state.sensor_history
    
    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    
    # Append to rolling chart lists
    history['Air temperature [K]'].append(current['Air temperature [K]'])
    history['Process temperature [K]'].append(current['Process temperature [K]'])
    history['Rotational speed [rpm]'].append(current['Rotational speed [rpm]'])
    history['Torque [Nm]'].append(current['Torque [Nm]'])
    history['Tool wear [min]'].append(current['Tool wear [min]'])
    history['Timestamp'].append(now_str)
    history['Failure Probability'].append(prob * 100) # Save as percentage
    history['Health Score'].append(health_score)
    
    # Maintain rolling limits of 50 samples
    for key in history:
        if len(history[key]) > 50:
            history[key].pop(0)
            
    # Append to history log memory table (including recommendation)
    log_entry = {
        'Timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'Machine Status': combined_status,
        'Failure Probability': f"{prob * 100:.1f}%",
        'Health Score': health_score,
        'Risk Level': risk_level,
        'Air Temperature [K]': current['Air temperature [K]'],
        'Process Temperature [K]': current['Process temperature [K]'],
        'Rotational Speed [rpm]': current['Rotational speed [rpm]'],
        'Torque [Nm]': current['Torque [Nm]'],
        'Tool Wear [min]': current['Tool wear [min]'],
        'Maintenance Recommendation': get_recommendation_string_for_log()
    }
    st.session_state.history_log.insert(0, log_entry) # Keep newest at the top
    
    # Maintain log buffer size (100 items limit)
    if len(st.session_state.history_log) > 100:
        st.session_state.history_log.pop()

# ----------------- NAVIGATION ROUTING -----------------
# Navigation controls
st.sidebar.markdown(f"### Navigation")
navigation = st.sidebar.radio(
    "Go To",
    [
        "📊 Dataset Dashboard", 
        "🔮 Manual Prediction", 
        "📡 Real-Time Monitoring", 
        "🏆 Model Performance"
    ]
)

# Sidebar System Health Status
st.sidebar.markdown("---")
st.sidebar.markdown("### System Health")
if pipeline is not None:
    st.sidebar.success("Model loaded successfully!")
else:
    st.sidebar.error("Model file not found!")
    st.sidebar.info("Please run `python train_model.py` first to train the ML pipeline.")

if stats is not None:
    st.sidebar.success("Dataset loaded successfully!")
else:
    st.sidebar.warning("Dataset not found locally!")

# App Title & Subtitle
st.markdown("<div class='main-title'>Industrial Equipment Failure & Maintenance Profiler</div>", unsafe_allow_html=True)
st.markdown("<div class='main-subtitle'>AI-Powered Predictive Maintenance System (UG Level 1 Project)</div>", unsafe_allow_html=True)

# ----------------- PAGE 1: DATASET DASHBOARD -----------------
if navigation == "📊 Dataset Dashboard":
    st.markdown("### 📊 Dataset Dashboard & Exploratory Data Analysis (EDA)")
    
    if stats is None:
        st.error("🚨 **Dataset Missing**: The original dataset file (`dataset/ai4i2020.csv`) was not found.")
        st.info("💡 **Action Required**: Please verify the training script runs completely to retrieve the data.")
        st.stop()
        
    total, normal, failures, failure_rate, df = stats
    
    # KPI metrics row
    st.markdown("#### 📈 Key Dataset Statistics")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Total Records</div>
            <div class='metric-value'>{total:,}</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Normal Operations</div>
            <div class='metric-value' style='color:#059669;'>{normal:,}</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Machine Failures</div>
            <div class='metric-value' style='color:#DC2626;'>{failures:,}</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Failure Rate</div>
            <div class='metric-value' style='color:#D97706;'>{failure_rate:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Display raw data preview
    st.markdown("#### 🗂️ Data Preview (First 5 Rows)")
    st.dataframe(df.head(), use_container_width=True)
    
    st.markdown("---")
    st.markdown("#### 🎨 Exploratory Data Analysis Visualizations")
    
    plots_path = "reports/plots"
    if not os.path.exists(plots_path) or len(os.listdir(plots_path)) == 0:
        st.warning("EDA plots are missing from `reports/plots/`. Please ensure `train_model.py` was run completely.")
    else:
        plot_tabs = st.tabs([
            "🎯 Target Distribution", 
            "🌡️ Temperature Metrics", 
            "🔄 Speed & Torque", 
            "🔧 Tool Wear", 
            "🔗 Correlation Heatmap", 
            "📊 Feature vs Failure Boxplots"
        ])
        
        with plot_tabs[0]:
            st.markdown("##### Machine Failure Class Distribution")
            st.image(os.path.join(plots_path, "machine_failure_dist.png"), caption="Shows target class imbalance", use_container_width=True)
            
        with plot_tabs[1]:
            st.markdown("##### Temperature Metrics Distribution")
            c1, c2 = st.columns(2)
            with c1:
                st.image(os.path.join(plots_path, "air_temperature_temp_dist.png"), caption="Air Temperature distribution by class", use_container_width=True)
            with c2:
                st.image(os.path.join(plots_path, "process_temperature_temp_dist.png"), caption="Process Temperature distribution by class", use_container_width=True)
                
        with plot_tabs[2]:
            st.markdown("##### Rotational Speed & Torque Distribution")
            c1, c2 = st.columns(2)
            with c1:
                st.image(os.path.join(plots_path, "rotational_speed_speed_dist.png"), caption="Rotational Speed (rpm) distribution", use_container_width=True)
            with c2:
                st.image(os.path.join(plots_path, "torque_torque_dist.png"), caption="Torque (Nm) distribution", use_container_width=True)
                
        with plot_tabs[3]:
            st.markdown("##### Tool Wear Distribution")
            st.image(os.path.join(plots_path, "tool_wear_wear_dist.png"), caption="Tool Wear (min) distribution", use_container_width=True)
            
        with plot_tabs[4]:
            st.markdown("##### Feature Correlation Heatmap")
            st.image(os.path.join(plots_path, "correlation_heatmap.png"), caption="Correlation Heatmap", use_container_width=True)
            
        with plot_tabs[5]:
            st.markdown("##### Feature Boxplots grouped by Failure")
            st.image(os.path.join(plots_path, "features_vs_failure.png"), caption="Boxplots showing features vs failures", use_container_width=True)

# ----------------- PAGE 2: MANUAL PREDICTION -----------------
elif navigation == "🔮 Manual Prediction":
    st.markdown("### 🔮 Manual Machine Health Predictor")
    st.markdown("Enter custom values to evaluate specific operating boundary conditions against the model.")
    
    if pipeline is None:
        st.error("🚨 **ML Model Missing**: The trained pipeline (`models/failure_model.pkl`) was not found.")
        st.stop()
        
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### ⚙️ Machine Sensor Inputs")
        with st.form("manual_prediction_form"):
            type_display = st.selectbox(
                "Machine Variant / Type",
                options=["L (Low Quality)", "M (Medium Quality)", "H (High Quality)"]
            )
            type_val = type_display[0]
            
            air_temp = st.number_input("Air Temperature [K]", min_value=0.0, max_value=350.0, value=300.0, step=0.1)
            process_temp = st.number_input("Process Temperature [K]", min_value=0.0, max_value=350.0, value=310.0, step=0.1)
            rotational_speed = st.number_input("Rotational Speed [rpm]", min_value=0, max_value=5000, value=1500, step=10)
            torque = st.number_input("Torque [Nm]", min_value=0.0, max_value=150.0, value=40.0, step=0.1)
            tool_wear = st.number_input("Tool Wear [min]", min_value=0, max_value=500, value=100, step=1)
            
            submit_btn = st.form_submit_button("Predict Machine Failure")
            
    with col2:
        st.markdown("#### 🔍 Prediction Analysis & Recommendations")
        
        validation_error = False
        if air_temp <= 0 or process_temp <= 0 or rotational_speed <= 0 or torque < 0 or tool_wear < 0:
            st.error("❌ **Invalid Inputs**: Sensor readings cannot be negative or zero.")
            validation_error = True
            
        if not validation_error and process_temp < air_temp:
            st.warning("⚠️ **Warning**: Process temperature is lower than air temperature. Please check input values.")
            
        if not submit_btn:
            st.info("Click **Predict Machine Failure** to evaluate details.")
        elif submit_btn and not validation_error:
            input_df = pd.DataFrame([{
                'Type': type_val,
                'Air temperature [K]': air_temp,
                'Process temperature [K]': process_temp,
                'Rotational speed [rpm]': rotational_speed,
                'Torque [Nm]': torque,
                'Tool wear [min]': tool_wear
            }])
            
            try:
                prediction = pipeline.predict(input_df)[0]
                prob = pipeline.predict_proba(input_df)[0][1]
                
                if prediction == 1:
                    st.markdown(f"""
                    <div class='result-failure'>
                        <div class='result-title' style='color:#DC2626;'>⚠️ FAILURE RISK DETECTED</div>
                        <h2 style='color:#B91C1C; margin-top:1rem;'>Failure Probability: {prob * 100:.1f}%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(float(prob))
                    
                    st.markdown("#### 🛠️ Urgent Maintenance Recommendations")
                    recs = []
                    if tool_wear > 200:
                        recs.append("🔴 **Replace Tooling**: Wear exceeds 200 min.")
                    if torque > 60 or rotational_speed > 2500:
                        recs.append("🔴 **Mechanical Load Reduction**: High speed/torque values detected.")
                    if (process_temp - air_temp) < 8.5:
                        recs.append("🔴 **Check Heat Dissipation**: Small thermal gradient between process and ambient air.")
                    if process_temp > 311:
                        recs.append("🔴 **Cool Down Period**: High temperature warning.")
                    if not recs:
                        recs.append("🟡 **Schedule Maintenance**: General anomalies found.")
                    
                    for r in recs:
                        st.write(r)
                else:
                    st.markdown(f"""
                    <div class='result-normal'>
                        <div class='result-title' style='color:#059669;'>✅ NORMAL OPERATION</div>
                        <h2 style='color:#047857; margin-top:1rem;'>Failure Probability: {prob * 100:.1f}%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(float(prob))
                    
                    st.markdown("#### 📋 Recommended Operations")
                    st.write("🟢 **Continue Normal Operations**")
                    st.write("🟢 **Follow Schedule**")
                    st.write("🟢 **Monitor Tool Wear**")
                    
                st.markdown("---")
                st.info("**Educational Disclaimer**: Educational decision-support tool only.")
            except Exception as e:
                st.error(f"Failed to generate prediction: {e}")

# ----------------- PAGE 3: REAL-TIME MONITORING (PHASE 3) -----------------
elif navigation == "📡 Real-Time Monitoring":
    st.markdown("### 📡 Real-Time IoT Sensor Monitoring Simulation")
    st.markdown("This dashboard simulates live machinery sensor telemetry and performs real-time failure prediction on every update.")
    
    if pipeline is None:
        st.error("🚨 **ML Model Missing**: The trained pipeline (`models/failure_model.pkl`) was not found.")
        st.stop()
        
    # Sidebar: Machine Selector & Controls
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Asset Identification")
    selected_machine = st.sidebar.selectbox(
        "Select Industrial Asset",
        ["Machine 001 (CNC Milling)", "Machine 002 (Lathe Spindle)", "Machine 003 (Drill Press)"],
        help="Selects which virtual IoT asset is monitored on the dashboard below."
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📡 IoT Stream Controller")
    
    # Standardised Buttons for Simulation Controls
    col_play, col_pause = st.sidebar.columns(2)
    if col_play.button("▶️ Start Simulation", use_container_width=True, help="Ingest live simulation telemetry"):
        st.session_state.monitoring_active = True
    if col_pause.button("⏸️ Pause Simulation", use_container_width=True, help="Temporarily pause the stream"):
        st.session_state.monitoring_active = False
        
    col_reset, col_clear = st.sidebar.columns(2)
    if col_reset.button("🔄 Reset Sensors", use_container_width=True, help="Reset sensors back to normal baseline"):
        st.session_state.current_sensors = {
            'Type': 'L',
            'Air temperature [K]': 300.0,
            'Process temperature [K]': 310.0,
            'Rotational speed [rpm]': 1500,
            'Torque [Nm]': 40.0,
            'Tool wear [min]': 0.0
        }
        st.sidebar.success("Sensors reset to baseline!")
        st.rerun()
        
    if col_clear.button("🗑️ Clear History", use_container_width=True, help="Wipe rolling memory history log and logs"):
        st.session_state.history_log = []
        st.session_state.sensor_history = {
            'Air temperature [K]': [],
            'Process temperature [K]': [],
            'Rotational speed [rpm]': [],
            'Torque [Nm]': [],
            'Tool wear [min]': [],
            'Timestamp': [],
            'Failure Probability': [],
            'Health Score': []
        }
        st.sidebar.success("History log wiped!")
        st.rerun()
        
    sim_mode = st.sidebar.selectbox(
        "Simulation Anomaly Mode",
        ["Normal Operation", "High Temperature Anomaly", "High Load Anomaly", "Tool Depletion Anomaly"],
        help="Normal: grad variation; High Temp: ambient & process rises; Load: high torque/low rpm; Tool: rapid wear."
    )
    
    # Active Asset Header Indicator
    st.markdown(f"#### 🩺 Active Asset: <span style='color:#1E3A8A;'>{selected_machine}</span>", unsafe_allow_html=True)
    
    # Run the simulation update step if active
    if st.session_state.monitoring_active:
        update_simulated_sensors(sim_mode)
        
    # Evaluate current state using pipeline and decouple rules from ML
    prediction, prob, health_score, risk_level, ml_status, op_alert, op_status, op_msg, combined_status = calculate_health_and_prediction()
    
    # Log the metrics
    if st.session_state.monitoring_active:
        record_monitoring_tick(prob, health_score, risk_level, combined_status)
        
    # DISPLAY PANEL LAYOUT
    # Row 1: KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    
    with k1:
        if combined_status == "Normal":
            status_html = f"<div class='status-normal'>{combined_status.upper()}</div>"
        elif combined_status == "Warning":
            status_html = f"<div class='status-warning'>{combined_status.upper()}</div>"
        else:
            status_html = f"<div class='status-critical'>{combined_status.upper()}</div>"
            
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Machine Status</div>
            <div style='margin-top:0.5rem;'>{status_html}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with k2:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Failure Probability</div>
            <div class='metric-value' style='color:#EF4444;'>{prob*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    with k3:
        if health_score >= 80:
            health_color = "#10B981"
        elif health_score >= 50:
            health_color = "#F59E0B"
        else:
            health_color = "#EF4444"
            
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Health Score</div>
            <div class='metric-value' style='color:{health_color};'>{health_score:.1f} / 100</div>
        </div>
        """, unsafe_allow_html=True)
        
    with k4:
        if risk_level == "LOW RISK":
            risk_color = "#10B981"
        elif risk_level == "MEDIUM RISK":
            risk_color = "#F59E0B"
        else:
            risk_color = "#EF4444"
            
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-title'>Risk Level</div>
            <div class='metric-value' style='color:{risk_color};'>{risk_level}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Row 2: Live Metrics Grid
    st.markdown("#### 📡 Current Real-Time Sensor Telemetry")
    current = st.session_state.current_sensors
    s1, s2, s3, s4, s5 = st.columns(5)
    
    s1.metric("Air Temperature", f"{current['Air temperature [K]']:.2f} K")
    s2.metric("Process Temperature", f"{current['Process temperature [K]']:.2f} K")
    s3.metric("Rotational Speed", f"{current['Rotational speed [rpm]']} rpm")
    s4.metric("Torque", f"{current['Torque [Nm]']:.2f} Nm")
    s5.metric("Tool Wear", f"{current['Tool wear [min]']:.1f} min")
    
    st.markdown("---")
    
    # Row 3: Alerts & Rule-Based Diagnostics
    col_alert, col_rec = st.columns([1, 1])
    
    with col_alert:
        st.markdown("#### 🚨 Decoupled Alerts Dashboard")
        
        st.markdown("**🧠 ML Model Predictor Alert:**")
        if risk_level == "HIGH RISK":
            st.error(f"🚨 **HIGH FAILURE RISK** (Probability: {prob*100:.1f}%) — IMMEDIATE INSPECTION RECOMMENDED")
        elif risk_level == "MEDIUM RISK":
            st.warning(f"⚠️ **MEDIUM FAILURE RISK** (Probability: {prob*100:.1f}%) — MONITOR MACHINE CLOSELY")
        else:
            st.success(f"✅ **LOW FAILURE RISK** (Probability: {prob*100:.1f}%) — ML model predicts normal operation")
            
        st.markdown("**🛡️ Operational Safety Alert:**")
        if op_status == "Critical":
            st.error(op_msg)
        elif op_status == "Warning":
            st.warning(op_msg)
        else:
            st.success(op_msg)
            
    with col_rec:
        st.markdown("#### 🛠️ Rule-Based Maintenance Diagnostics")
        rec_list = []
        
        if current['Tool wear [min]'] > 200:
            rec_list.append("🔧 **Replace Cutting Tool Bit**: Tool wear has depleted past safe wear parameters (> 200 min).")
        if current['Torque [Nm]'] > 60:
            rec_list.append("🔧 **Reduce Feed Force / Load**: Excessive spindle torque is causing motor stress.")
        if current['Rotational speed [rpm]'] > 2500:
            rec_list.append("🔧 **Decrease Speed**: Rotational speed is extreme (> 2500 rpm), increase torque or reduce power.")
        if (current['Process temperature [K]'] - current['Air temperature [K]']) < 8.6:
            rec_list.append("🔧 **Inspect Cooling & Ventilation**: High heat dissipation index. Clean filters and ventilation.")
        if current['Process temperature [K]'] > 311:
            rec_list.append("🔧 **Schedule Cool Down**: Spindle process heat exceeds 311 Kelvin.")
            
        if not rec_list and combined_status == "Normal":
            rec_list.append("🟢 **No Action Required**: Keep monitoring live sensors. Spindle components operating efficiently.")
        elif not rec_list:
            rec_list.append("🟡 **Standard Visual Inspection**: General degradation detected. Verify calibration of physical sensors.")
            
        for r in rec_list:
            st.write(r)
            
    st.markdown("---")
    
    # Row 4: Rolling Trend Charts
    st.markdown("#### 📉 Live Rolling Trend Charts (Latest 50 Telemetry Readings)")
    
    hist = st.session_state.sensor_history
    if len(hist['Timestamp']) == 0:
        st.info("Start the stream simulation in the sidebar to populate live charts.")
    else:
        hist_df = pd.DataFrame(hist)
        
        chart_tab1, chart_tab2, chart_tab3 = st.tabs([
            "🌡️ Thermal Trends", 
            "🔄 Load & Speed", 
            "⚙️ Health & Failure Probability"
        ])
        
        with chart_tab1:
            st.line_chart(hist_df.set_index('Timestamp')[['Air temperature [K]', 'Process temperature [K]']], use_container_width=True)
            
        with chart_tab2:
            c_s, c_t = st.columns(2)
            with c_s:
                st.markdown("##### Spindle Speed [rpm]")
                st.line_chart(hist_df.set_index('Timestamp')['Rotational speed [rpm]'], use_container_width=True)
            with c_t:
                st.markdown("##### Torque [Nm]")
                st.line_chart(hist_df.set_index('Timestamp')['Torque [Nm]'], use_container_width=True)
                
        with chart_tab3:
            c_h, c_p = st.columns(2)
            with c_h:
                st.markdown("##### Machine Health History")
                st.line_chart(hist_df.set_index('Timestamp')['Health Score'], use_container_width=True)
            with c_p:
                st.markdown("##### Failure Probability History (%)")
                st.line_chart(hist_df.set_index('Timestamp')['Failure Probability'], use_container_width=True)
                
    st.markdown("---")
    
    # Row 5: Prediction Logs and Download Section
    col_table, col_dl = st.columns([3, 1])
    
    with col_table:
        st.markdown("#### 📜 Telemetry Event Log")
    with col_dl:
        if st.session_state.history_log:
            df_download = pd.DataFrame(st.session_state.history_log)
            csv_data = df_download.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Monitoring Report",
                data=csv_data,
                file_name=f"predictive_maintenance_{selected_machine.split()[1].lower()}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
                help="Wipes the current memory event history log and download it as CSV"
            )
            
    if not st.session_state.history_log:
        st.info("Log is empty. Start simulation stream to record telemetry events.")
    else:
        st.dataframe(pd.DataFrame(st.session_state.history_log), use_container_width=True)
        
    # Auto-refresh loop
    if st.session_state.monitoring_active:
        time.sleep(1.2)
        st.rerun()

# ----------------- PAGE 4: MODEL PERFORMANCE -----------------
elif navigation == "🏆 Model Performance":
    st.markdown("### 🏆 Machine Learning Model Comparison")
    st.markdown("We trained and compared three different classification algorithms using a stratified train-test split.")
    
    if model_metrics_df is None:
        st.error("🚨 **Metrics File Missing**: The evaluation report (`reports/model_results.csv`) was not found.")
        st.stop()
        
    st.markdown(f"#### 🚀 Selected and Serialized Model: `{selected_model_name}`")
    st.markdown("#### 📋 Detailed Classifier Metric Comparison")
    st.dataframe(
        model_metrics_df.style.highlight_max(subset=['Accuracy', 'Precision', 'Recall', 'F1-Score'], color='#D1FAE5')
                             .highlight_min(subset=['Accuracy', 'Precision', 'Recall', 'F1-Score'], color='#FEE2E2'),
        use_container_width=True
    )
    
    st.markdown(r"""
    *   **Accuracy**: Overall proportion of correct predictions.
    *   **Precision**: Ability of the classifier not to label a normal case as failure. $\frac{TP}{TP + FP}$
    *   **Recall (Sensitivity)**: Ability of the classifier to find all actual machine failures. $\frac{TP}{TP + FN}$
    *   **F1-Score**: Harmonic mean of Precision and Recall. $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$
    """)
    
    st.markdown("#### 📊 Metric Visualization")
    melted_df = model_metrics_df.melt(id_vars='Model', value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score'], var_name='Metric', value_name='Value')
    
    fig, ax = plt.subplots(figsize=(10, 5))
    import seaborn as sns
    sns.barplot(data=melted_df, x='Model', y='Value', hue='Metric', ax=ax, palette='Blues_d')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Classifier Performance Metrics Comparison')
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.2f}',
                        xy=(p.get_x() + p.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("---")
    st.markdown("""
    ### ⚙️ Why did we select this model?
    
    For predictive maintenance, we prioritize **Recall (Sensitivity)** of the failure class (1) over raw **Accuracy**:
    1.  **High Cost of Missed Failures**: Unscheduled downtime, production loss, and catastrophic machinery damage.
    2.  **Low Cost of False Alarms**: Quick visual inspections are cheap compared to full rebuilds.
    3.  **Class Imbalance**: Highly skewed targets necessitate prioritizing recall.
    
    *   **Logistic Regression**: Recall ~82%, Precision ~14% (excessive false alarms).
    *   **Decision Tree**: High speed/interpretability, slightly lower recall than RF.
    *   **Random Forest**: Maximum Recall (~90%) with F1-score (~0.46), giving the best predictive maintenance profile.
    """)
