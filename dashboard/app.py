import streamlit as st
import numpy as np
import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt
import os

# --- Page Configuration ---
st.set_page_config(page_title="Zero-Trust SOC Dashboard", layout="wide")
st.title("🛡️ Zero-Trust SOC: AI Anomaly Detection")
st.markdown("Real-time behavioral anomaly detection powered by Hybrid Multi-Head Attention & LightGBM.")

# --- Load Data & Models ---
@st.cache_resource
def load_system():
    # Paths assume you are running from the /dashboard directory
    X_sequences = np.load('../data/processed/X_sequences.npy', allow_pickle=True).astype(np.float32)
    y = np.load('../data/processed/y_labels.npy', allow_pickle=True)
    mse_scores = np.load('../data/processed/mse_scores.npy')
    
    with open('../data/models/lgbm_classifier.pkl', 'rb') as f:
        clf = pickle.load(f)
    with open('../data/models/feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
        
    return X_sequences, y, mse_scores, clf, feature_names

X_sequences, y, mse_scores, clf, feature_names = load_system()

# --- Reconstruct the Hybrid Feature Space ---
X_tabular = X_sequences[:, -1, :]
y_binary = np.where(y == 'normal', 0, 1)
normal_mse = mse_scores[y_binary == 0]
median_normal = np.median(normal_mse)
deviation_scores = np.abs(mse_scores - median_normal).reshape(-1, 1)
X_combined = np.hstack((X_tabular, deviation_scores))

# Create a DataFrame for easier handling
df_features = pd.DataFrame(X_combined, columns=feature_names)
df_features['Actual_Label'] = y

# Calculate AI Risk Scores (Probability of being an anomaly)
classes = list(clf.classes_)
normal_idx = classes.index('normal')
probabilities = clf.predict_proba(X_combined)
risk_scores = (1.0 - probabilities[:, normal_idx]) * 100
df_features['AI_Risk_Score'] = risk_scores

# --- Sidebar: SOC Filters ---
st.sidebar.header("SOC Alert Filters")
risk_threshold = st.sidebar.slider("Risk Score Threshold (%)", min_value=0, max_value=100, value=75, step=5)

# Filter the dataframe based on the threshold
alerts = df_features[df_features['AI_Risk_Score'] >= risk_threshold].copy()
st.sidebar.metric(label="Critical Alerts Triggered", value=len(alerts))

# --- Main Dashboard ---
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("High-Risk Event Queue")
    st.dataframe(
        alerts[['AI_Risk_Score', 'Actual_Label', 'transformer_deviation', 'rolling_failures_5']]
        .sort_values(by='AI_Risk_Score', ascending=False)
        .style.background_gradient(cmap='Reds', subset=['AI_Risk_Score'])
    )

with col2:
    st.subheader("AI Explainability (SHAP Analysis)")
    if len(alerts) > 0:
        # Let the analyst select an alert to investigate
        selected_index = st.selectbox(
            "Select an Alert ID to investigate:", 
            alerts.index.tolist(), 
            format_func=lambda x: f"Event ID: {x} | Risk: {alerts.loc[x, 'AI_Risk_Score']:.1f}% | Type: {alerts.loc[x, 'Actual_Label']}"
        )
        
        st.markdown(f"**Investigating Event ID:** {selected_index}")
        
        # --- SHAP Calculation ---
        # We use a TreeExplainer for LightGBM
        explainer = shap.TreeExplainer(clf)
        # We drop the labels/scores before passing to SHAP
        X_explain = df_features.drop(columns=['Actual_Label', 'AI_Risk_Score'])
        
        # Extract the exact row as a DataFrame
        row_to_explain = X_explain.iloc[[selected_index]]
        shap_values = explainer.shap_values(row_to_explain)
        
        # Extract the shap values for the anomaly class
        anomaly_class_idx = 1 if normal_idx == 0 else 0
        
        # Handle LightGBM's varying SHAP output formats (list vs array)
        if isinstance(shap_values, list):
            vals_to_plot = shap_values[anomaly_class_idx]
        else:
            vals_to_plot = shap_values
            
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # THE FIX: Use summary_plot with plot_type="bar" 
        shap.summary_plot(
            vals_to_plot, 
            row_to_explain, 
            plot_type="bar", 
            feature_names=feature_names,
            max_display=8,
            show=False
        )
        
        plt.title("What drove the AI to flag this event?", pad=20)
        plt.tight_layout()
        st.pyplot(fig)
        
        st.info(
            "**How to read this chart:** Features with the longest bars are the main reasons the AI flagged this event. "
            "For example, a massive bar for `transformer_deviation` indicates severe sequential chaos (Impossible Travel), "
            "while a massive bar for `rolling_failures_5` indicates a Brute Force attack."
        )
    else:
        st.success("No alerts above the current threshold. The network is secure.")