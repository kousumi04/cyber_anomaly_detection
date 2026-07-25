Markdown
# 🛡️ Zero-Trust SOC: Hybrid AI Anomaly Detection

## Overview
This repository contains a cybersecurity SOC anomaly detection system that generates synthetic enterprise access telemetry, learns behavioral baselines, classifies suspicious event sequences, and presents analyst-facing risk scores with SHAP explanations.

Traditional rules-based Security Operations Centers (SOC) suffer from massive Alert Fatigue. To solve this, I engineered a **Paranoid Zero-Trust Architecture** utilizing a Hybrid Deep Learning and Gradient Boosting pipeline. It mathematically baselines normal sequence behavior and aggressively hunts for deviations, achieving **100% Brute Force interception** and **95% overall accuracy** while strictly maintaining a 5% operational overhead.

## Architecture
The system operates in two core phases:
1. **The Sequence Baseline (Transformer Autoencoder):** Ingests 10-step rolling windows of enterprise telemetry. It utilizes a Multi-Head Self-Attention mechanism to calculate the absolute deviation from normal baseline behavior, assigning a mathematical chaos score to sequence anomalies (e.g., Impossible Travel).
2. **The Hybrid Classifier (SMOTE + LightGBM):** Evaluates engineered tabular features alongside the Transformer's deviation score. We utilized SMOTE to synthetically balance minority threat classes, curing the SOC alert fatigue and generating a highly precise AI Risk Probability score.

## Repository Structure
```text
cyber_anomaly_detection/
│
├── data/
│   ├── processed/             # Final engineered datasets (.npy)
│   └── models/                # Serialized architectures (.pkl, .keras)
│
├── src/
│   ├── data_generator.py      # Generates synthetic enterprise telemetry
│   ├── feature_engineering.py # Builds temporal and geospatial features
│   ├── model_lstm.py          # Trains the Transformer Autoencoder
│   ├── evaluate_lstm.py       # Calculates sequence deviation metrics
│   └── model_classifier.py    # Trains the final LightGBM detection engine
│
├── dashboard/
│   └── app.py                 # The Streamlit & SHAP Explainability UI
│
├── requirements.txt           # Python dependencies
├── SOC_Anomaly_Detection_Report.pdf 
└── README.md                  
Setup & Installation
Clone the repository and navigate to the root directory.

Ensure you have Python 3.9+ installed.

Install the required dependencies:

Bash
pip install -r requirements.txt
(Dependencies include: numpy, pandas, scikit-learn, tensorflow, lightgbm, imbalanced-learn, shap, streamlit, matplotlib)

How to Run the Pipeline
1. Generate the Data & Features
Navigate to the src/ directory and execute the data pipeline to build the sliding-window sequences and tabular features.

Bash
cd src
python data_generator.py
python feature_engineering.py
2. Train the Detection Engine
Train the unsupervised Transformer and the supervised LightGBM classifier.

Bash
python model_lstm.py
python evaluate_lstm.py
python model_classifier.py
3. Launch the SOC Analyst Dashboard
Launch the Streamlit UI to view the Ranked Alert Queue, the SHAP Explainability charts, and the Entity History Views.

Bash
cd ../dashboard
streamlit run app.py
Hackathon Deliverables Addressed
Synthetic Data Generator: Generates behavioral baselines and injected attack vectors (data_generator.py).

Baseline Profiling Model: Multi-Head Attention Autoencoder for normal behavior representation (model_lstm.py).

Sequence-Aware Detection: Ingests 10-step telemetry windows (evaluate_lstm.py).

Anomaly Classification: Categorizes specific threats like Brute Force and Impossible Travel (model_classifier.py).

Explainability Layer: Dynamic feature attribution utilizing SHAP trees (app.py).

Analyst Dashboard: Ranked queues and complete Entity History timeline view (app.py).

Report: See SOC_Anomaly_Detection_Report.pdf for assumptions and known limitations.
