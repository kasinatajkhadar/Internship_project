import os
import joblib
import pandas as pd
import numpy as np

# Load model pipeline
model_path = "models/failure_model.pkl"
if not os.path.exists(model_path):
    print("Error: Model not found.")
    exit(1)
    
pipeline = joblib.load(model_path)

# Mock session state
current_sensors = {
    'Type': 'L',
    'Air temperature [K]': 300.0,
    'Process temperature [K]': 310.0,
    'Rotational speed [rpm]': 1500,
    'Torque [Nm]': 40.0,
    'Tool wear [min]': 0.0
}

LOW_RISK_THRESHOLD = 0.30
MEDIUM_RISK_THRESHOLD = 0.70

def simulate_step(sensors, mode="Normal Operation"):
    current = sensors.copy()
    if mode == "Normal Operation":
        air_change = np.random.uniform(-0.15, 0.15)
        new_air = np.clip(current['Air temperature [K]'] + air_change, 298.0, 302.0)
        process_change = np.random.uniform(-0.1, 0.1)
        new_process = np.clip(current['Process temperature [K]'] + process_change, new_air + 9.5, new_air + 10.5)
        wear_increment = np.random.uniform(0.2, 0.6)
        new_wear = current['Tool wear [min]'] + wear_increment
        torque_change = np.random.uniform(-1.5, 1.5)
        new_torque = np.clip(current['Torque [Nm]'] + torque_change, 35.0, 45.0)
        new_speed = np.clip(60000 / new_torque + np.random.normal(0, 20), 1300, 1700)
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
        new_speed = np.clip(60000 / new_torque - np.random.uniform(10, 50), 1000, 1600)
    elif mode == "Tool Depletion Anomaly":
        new_air = np.clip(current['Air temperature [K]'] + np.random.uniform(-0.1, 0.1), 298.0, 302.0)
        new_process = np.clip(current['Process temperature [K]'] + np.random.uniform(-0.1, 0.1), new_air + 9.5, new_air + 10.5)
        wear_increment = np.random.uniform(6.0, 14.0)
        new_wear = np.clip(current['Tool wear [min]'] + wear_increment, 0.0, 260.0)
        new_torque = np.clip(current['Torque [Nm]'] + np.random.uniform(-1, 1), 35.0, 45.0)
        new_speed = np.clip(60000 / new_torque + np.random.normal(0, 20), 1300, 1700)
        
    return {
        'Type': current['Type'],
        'Air temperature [K]': round(new_air, 2),
        'Process temperature [K]': round(new_process, 2),
        'Rotational speed [rpm]': int(new_speed),
        'Torque [Nm]': round(new_torque, 2),
        'Tool wear [min]': round(new_wear, 2)
    }

def evaluate(current):
    input_df = pd.DataFrame([current])
    prediction = pipeline.predict(input_df)[0]
    prob = pipeline.predict_proba(input_df)[0][1]
    
    prob_deduction = prob * 60.0
    penalties = 0.0
    if current['Tool wear [min]'] > 200:
        penalties += min(15.0, (current['Tool wear [min]'] - 200) * 0.3)
    temp_diff = current['Process temperature [K]'] - current['Air temperature [K]']
    if temp_diff < 8.6:
        penalties += min(15.0, (8.6 - temp_diff) * 5.0)
    if current['Process temperature [K]'] > 311.0:
        penalties += min(10.0, (current['Process temperature [K]'] - 311.0) * 2.0)
    if current['Torque [Nm]'] > 60.0:
        penalties += min(10.0, (current['Torque [Nm]'] - 60.0) * 0.5)
    elif current['Torque [Nm]'] < 20.0:
        penalties += min(10.0, (20.0 - current['Torque [Nm]']) * 0.5)
        
    health_score = max(0.0, min(100.0, 100.0 - prob_deduction - penalties))
    health_score = round(health_score, 1)
    
    if prob < LOW_RISK_THRESHOLD:
        risk_level = "LOW RISK"
        ml_status = "Normal"
    elif prob < MEDIUM_RISK_THRESHOLD:
        risk_level = "MEDIUM RISK"
        ml_status = "Warning"
    else:
        risk_level = "HIGH RISK"
        ml_status = "Critical"
        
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
            
    status_hierarchy = {"Normal": 0, "Warning": 1, "Critical": 2}
    combined_val = max(status_hierarchy[ml_status], status_hierarchy[op_status])
    
    if combined_val == 0:
        combined_status = "Normal"
    elif combined_val == 1:
        combined_status = "Warning"
    else:
        combined_status = "Critical"
        
    return prediction, prob, health_score, risk_level, ml_status, op_alert, op_status, op_msg, combined_status

# Test Scenarios
scenarios = {
    "Normal Operation": {
        'Type': 'L', 'Air temperature [K]': 300.0, 'Process temperature [K]': 310.0,
        'Rotational speed [rpm]': 1500, 'Torque [Nm]': 40.0, 'Tool wear [min]': 0.0
    },
    "High Temperature Warning (Low ML Risk)": {
        'Type': 'L', 'Air temperature [K]': 301.0, 'Process temperature [K]': 312.81, # process heat > 311 K
        'Rotational speed [rpm]': 1500, 'Torque [Nm]': 40.0, 'Tool wear [min]': 50.0
    },
    "High Load Warning (Medium ML Risk)": {
        'Type': 'L', 'Air temperature [K]': 300.0, 'Process temperature [K]': 310.0,
        'Rotational speed [rpm]': 1120, 'Torque [Nm]': 65.0, 'Tool wear [min]': 100.0 # High torque
    },
    "Tool Wear Warning (High ML Risk / Failure prediction)": {
        'Type': 'L', 'Air temperature [K]': 300.0, 'Process temperature [K]': 310.0,
        'Rotational speed [rpm]': 1500, 'Torque [Nm]': 40.0, 'Tool wear [min]': 240.0 # wear > 200 min
    },
    "Critical Combination (Multiple threshold violations)": {
        'Type': 'L', 'Air temperature [K]': 300.0, 'Process temperature [K]': 313.0, # temp violation
        'Rotational speed [rpm]': 1100, 'Torque [Nm]': 67.0, 'Tool wear [min]': 220.0 # load & tool violation
    }
}

for name, sensors in scenarios.items():
    print(f"\n================ SCENARIO: {name} ================")
    print(f"Inputs: {sensors}")
    pred, prob, hs, risk, ml_st, op_al, op_st, op_msg, comb_st = evaluate(sensors)
    print(f"ML Failure Prob  : {prob*100:.1f}%")
    print(f"Risk Level (ML)  : {risk}")
    print(f"Operational Alert: {op_al}")
    print(f"Machine Status   : {comb_st.upper()}")
    print(f"Health Score     : {hs} / 100")
    print(f"Alert Message    : {op_msg}")
