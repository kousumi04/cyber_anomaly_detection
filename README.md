# Zero-Trust SOC: Hybrid AI Anomaly Detection

## How to Run Locally

This project is a Python-based cybersecurity anomaly detection dashboard. It uses saved model artifacts from `data/models/` and processed arrays from `data/processed/` to launch a Streamlit SOC analyst interface.

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

Python 3.9, 3.10, or 3.11 is recommended. `tensorflow` is installed only for Python `<=3.11` because the package is not available for every newer Python release.

### 3. Launch the dashboard

Run Streamlit from the `dashboard/` directory because the app loads model artifacts with relative paths:

```powershell
cd dashboard
streamlit run app.py
```

The dashboard opens in your browser and shows:

- Ranked Alert Queue
- Top Alerts Predicted by Class
- Explainability & Feature Attribution
- Entity History View

### 4. Generate the evaluation report

To recompute reporting metrics from the existing frozen model artifacts:

```powershell
cd src
python evaluate_system.py
```

This writes:

- `data/models/metrics_report.json`
- `data/models/system_risk_distribution.png`

This evaluation step does not retrain the model. It loads the saved classifier and existing processed arrays.

## Overview

This repository contains a cybersecurity SOC anomaly detection system that generates synthetic enterprise access telemetry, learns behavioral baselines, classifies suspicious event sequences, and presents analyst-facing risk scores with SHAP explanations.

The goal is to reduce alert fatigue in a Security Operations Center by ranking events according to model-estimated risk, grouping alerts by predicted threat type, and showing the features that contributed to each alert.

## Architecture

The system combines sequence modeling, tabular feature engineering, gradient boosted classification, and analyst-facing explainability.

### 1. Synthetic telemetry generation

`src/data_generator.py` creates synthetic enterprise access logs with normal behavior and injected attack patterns.

Generated fields include:

- `entity_id`: user, service account, or device identity
- `entity_type`: identity category
- `timestamp`: event time
- `source_ip`: origin IP address
- `geo_location`: latitude and longitude
- `auth_method`: authentication result or method
- `session_duration`: session length
- `device_fingerprint`: device identity string
- `label`: ground-truth class for evaluation

Current modeled labels include:

- `normal`
- `anomaly_brute_force`
- `anomaly_impossible_travel`

The evaluation report reserves space for additional SOC classes such as credential stuffing, lateral movement, device spoofing, low-and-slow exfiltration, and insider drift when those classes are available in model outputs.

### 2. Feature engineering and sequence creation

`src/preprocessor.py` converts raw logs into numeric features and 10-event rolling sequences.

Important engineered features:

- `hour_sin` and `hour_cos`: cyclical hour-of-day encoding. These represent time without creating a false jump between 23:00 and 00:00.
- `is_off_hours`: binary flag for activity outside normal working hours.
- `time_since_last_event`: seconds since the previous event for the same entity.
- `geo_distance_km`: distance from the entity's previous event location.
- `geo_velocity_km_s`: travel velocity implied by distance and time gap.
- `session_duration`: length of the session.
- `auth_method_encoded`: numeric encoding of authentication method.
- `entity_type_encoded`: numeric encoding of entity type. This should be stable for the same entity.
- `rolling_failures_5`: count of recent failed authentication events in a 5-event rolling window.

### 3. Transformer autoencoder baseline

`src/model_lstm.py` trains a Transformer-style sequence autoencoder on normal behavior sequences. The model learns how normal 10-event sequences usually look.

The autoencoder reconstructs each sequence. If a sequence is unusual, reconstruction error tends to increase.

The key output is:

- `mse_scores.npy`: mean squared reconstruction error for each sequence

`src/evaluate_lstm.py` converts these errors into a deviation view by comparing each event's MSE to the median normal MSE.

### 4. Hybrid LightGBM classifier

`src/model_classifier.py` combines:

- final timestep tabular features from each 10-event sequence
- Transformer deviation score

The combined feature matrix is used by a LightGBM classifier to predict event class. LightGBM is a gradient boosting framework that builds many decision trees and combines them into a strong classifier. It works well for tabular security features such as failed-login counts, geovelocity, time gaps, and session duration.

The classifier also uses SMOTE during training. SMOTE creates synthetic minority-class examples in feature space so the classifier sees more balanced training data. This helps with rare anomaly classes, where the number of normal events can be much larger than the number of attacks.

## Dashboard Guide

The Streamlit app in `dashboard/app.py` is organized for SOC analyst review.

### Ranked Alert Queue

The queue sorts alerts by `AI_Risk_Score`, where:

```text
AI_Risk_Score = (1 - probability_normal) * 100
```

A higher score means the classifier believes the event is less likely to be normal.

### Top Alerts Predicted by Class

Global top-risk alerts may be dominated by one high-confidence attack type. The dashboard therefore includes per-class tabs so analysts can inspect the highest-risk events for each predicted anomaly class.

### Explainability & Feature Attribution

The SHAP section explains why the model assigned the selected alert to its predicted class.

SHAP values estimate each feature's contribution to the model output:

- Large positive or negative absolute SHAP values mean the feature strongly affected the prediction.
- Near-zero SHAP values mean the feature had little influence for that specific alert.
- The chart is per-alert, not a global feature importance chart.

The dashboard also shows raw SHAP values so analysts can confirm whether small bars are genuinely small model contributions or a display issue.

### Entity History View

The entity history table shows the 10-event sequence that led to the selected alert.

Notes:

- `entity_type_encoded` is expected to repeat because an entity's type does not change from event to event.
- `hour_sin` and `hour_cos` can repeat when multiple events occur in the same hour bucket.
- `T-0` is the event that triggered the selected alert.
- `T-9` through `T-1` are prior context events.

## Evaluation Metrics

`src/evaluate_system.py` computes reporting metrics from existing predictions and probabilities.

### Accuracy

Accuracy is the fraction of all predictions that are correct.

```text
accuracy = correct_predictions / total_predictions
```

Accuracy can be misleading for anomaly detection because normal events usually dominate the dataset. A model can appear accurate by predicting normal most of the time, while still missing rare attacks.

### Precision

Precision answers: when the model predicts a class, how often is it right?

```text
precision = true_positives / (true_positives + false_positives)
```

High precision means fewer false alerts for analysts.

### Recall

Recall answers: of all real events in a class, how many did the model find?

```text
recall = true_positives / (true_positives + false_negatives)
```

High recall means fewer missed attacks.

### F1 Score

F1 is the harmonic mean of precision and recall.

```text
f1 = 2 * precision * recall / (precision + recall)
```

It is useful when both false positives and false negatives matter.

### AUPRC

AUPRC means Area Under the Precision-Recall Curve. It summarizes the tradeoff between precision and recall across probability thresholds.

AUPRC is especially important for rare anomaly classes because ROC-AUC can look optimistic under severe class imbalance.

### Precision at Top 1 Percent

Precision@top 1% simulates a realistic SOC alert budget.

The evaluator:

1. Sorts events by risk score descending.
2. Takes the top 1% of events.
3. Computes the fraction that are true anomalies.

This answers: if analysts can only investigate the highest-risk 1% of events, how useful is that queue?

### Confusion Matrix

The confusion matrix shows how true labels map to predicted labels.

Rows are true classes. Columns are predicted classes. Diagonal values are correct predictions. Off-diagonal values show which classes are being confused.

## Repository Structure

```text
cyber_anomaly_detection/
├── dashboard/
│   └── app.py                 # Streamlit SOC dashboard
├── data/
│   ├── models/                # Saved model artifacts and reports
│   ├── processed/             # Processed arrays used by models/dashboard
│   └── raw/                   # Generated synthetic logs
├── notebooks/
│   └── eda.ipynb              # Exploratory analysis
├── src/
│   ├── data_generator.py      # Synthetic telemetry generator
│   ├── evaluate_lstm.py       # Autoencoder deviation evaluation
│   ├── evaluate_system.py     # Final system reporting metrics
│   ├── explainability.py      # Explainability helpers
│   ├── model_classifier.py    # LightGBM classifier training pipeline
│   ├── model_lstm.py          # Transformer autoencoder training pipeline
│   └── preprocessor.py        # Feature engineering and sequence creation
├── requirements.txt
└── README.md
```

## Full Pipeline

The dashboard can run from existing artifacts. To rebuild the full pipeline from scratch, run these commands in order.

```powershell
cd src
python data_generator.py
python preprocessor.py
python model_lstm.py
python evaluate_lstm.py
python model_classifier.py
python evaluate_system.py
```

Training scripts overwrite model artifacts in `data/models/` and processed arrays in `data/processed/`. Use this full pipeline only when you intentionally want to regenerate data and retrain models.

## Generated Artifacts

Common generated files include:

- `data/raw/synthetic_access_logs.csv`
- `data/processed/X_sequences.npy`
- `data/processed/y_labels.npy`
- `data/processed/entity_ids.npy`
- `data/processed/mse_scores.npy`
- `data/processed/preprocessor.pkl`
- `data/models/lstm_autoencoder.keras`
- `data/models/lgbm_classifier.pkl`
- `data/models/feature_names.pkl`
- `data/models/classifier_policy.pkl`
- `data/models/metrics_report.json`
- `data/models/system_risk_distribution.png`

Most generated data and model files are ignored by Git to avoid committing large or machine-specific artifacts.

## Known Limitations

- The current trained classifier exposes `normal`, `anomaly_brute_force`, and `anomaly_impossible_travel`.
- Additional SOC classes require corresponding generated labels and retraining before the classifier can predict them.
- This project uses synthetic data, so results demonstrate pipeline behavior rather than production SOC performance.
- Model persistence can be sensitive to library versions. If unpickling warnings appear, use dependency versions close to the environment that created the artifacts.
