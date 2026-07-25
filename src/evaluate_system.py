import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
import json
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score

if __name__ == "__main__":
    print("Loading final system models and data...")
    # Load processed data
    X = np.load('../data/processed/X_sequences.npy', allow_pickle=True).astype(np.float32)
    y = np.load('../data/processed/y_labels.npy', allow_pickle=True)
    mse = np.load('../data/processed/mse_scores.npy')
    
    # Reconstruct the exact feature set used by LightGBM
    X_tabular = X[:, -1, :]
    y_binary = np.where(y == 'normal', 0, 1)
    
    # Calculate the deviation feature the model was trained on
    normal_mse = mse[y_binary == 0]
    median_normal = np.median(normal_mse)
    deviation_scores = np.abs(mse - median_normal).reshape(-1, 1)
    
    X_combined = np.hstack((X_tabular, deviation_scores))
    
    # Load the trained LightGBM Classifier
    with open('../data/models/lgbm_classifier.pkl', 'rb') as f:
        clf = pickle.load(f)
        
    print("Calculating AI Risk Scores...")
    # Predict the probability of the events. 
    # LightGBM predict_proba outputs an array of probabilities for each class.
    # We want the sum of probabilities for the anomaly classes (classes 0 and 1, assuming 'normal' is class 2)
    
    classes = list(clf.classes_)
    normal_idx = classes.index('normal')
    
    probabilities = clf.predict_proba(X_combined)
    y_pred = clf.predict(X_combined)
    
    # The Risk Score (0-100) is the probability that the event is NOT normal
    # It equals 1.0 minus the probability of the 'normal' class, multiplied by 100
    risk_scores = (1.0 - probabilities[:, normal_idx]) * 100

    expected_labels = [
        'anomaly_brute_force',
        'anomaly_impossible_travel',
        'anomaly_credential_stuffing',
        'anomaly_lateral_movement',
        'anomaly_device_spoofing',
        'anomaly_low_and_slow_exfiltration',
        'anomaly_insider_drift',
        'normal',
    ]
    labels = expected_labels

    auprc_per_class = {}
    for class_name in labels:
        if class_name not in classes:
            auprc_per_class[class_name] = None
            continue

        class_index = classes.index(class_name)
        auprc_per_class[class_name] = float(
            average_precision_score((y == class_name).astype(int), probabilities[:, class_index])
        )

    k = max(1, int(np.ceil(len(risk_scores) * 0.01)))
    top_k_indices = np.argsort(risk_scores)[::-1][:k]
    precision_at_top_1_percent = float(np.mean(y[top_k_indices] != 'normal'))

    metrics_report = {
        'classification_report': classification_report(
            y,
            y_pred,
            labels=labels,
            zero_division=0,
            output_dict=True,
        ),
        'auprc_per_class': auprc_per_class,
        'precision_at_top_1_percent': precision_at_top_1_percent,
        'top_1_percent_alert_count': int(k),
        'confusion_matrix': {
            'labels': labels,
            'matrix': confusion_matrix(y, y_pred, labels=labels).tolist(),
        },
    }

    os.makedirs('../data/models', exist_ok=True)
    metrics_path = '../data/models/metrics_report.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics_report, f, indent=2)

    print("\nClassification report:")
    print(classification_report(y, y_pred, labels=labels, zero_division=0))
    print("AUPRC per class:")
    for class_name, auprc in auprc_per_class.items():
        if auprc is None:
            print(f"  {class_name}: not available in frozen classifier classes")
        else:
            print(f"  {class_name}: {auprc:.4f}")
    print(f"Precision@top 1% risk budget ({k} events): {precision_at_top_1_percent:.4f}")
    print(f"Saved metrics report to '{metrics_path}'")
    
    # Separate scores for visualization
    normal_scores = risk_scores[y_binary == 0]
    anomaly_scores = risk_scores[y_binary == 1]
    
    print("Generating Security Proof Visualization...")
    plt.figure(figsize=(10, 6))
    
    # Plot the distributions
    plt.hist(normal_scores, bins=50, alpha=0.7, color='#4A90E2', label='Normal Behavior', density=True)
    plt.hist(anomaly_scores, bins=50, alpha=0.7, color='#E94A47', label='Confirmed Attacks', density=True)
    
    # Add an alert threshold line (e.g., SOC alerts trigger at a Risk Score of 75)
    alert_threshold = 75
    plt.axvline(alert_threshold, color='black', linestyle='dashed', linewidth=2, label=f'SOC Alert Threshold ({alert_threshold}+)')
    
    plt.title("System Defense Capability: AI Risk Score Distribution", fontsize=14, pad=15)
    plt.xlabel("Assigned Risk Score (0 - 100%)", fontsize=12)
    plt.ylabel("Event Density", fontsize=12)
    plt.legend(loc='upper center')
    plt.grid(True, alpha=0.3)
    
    # Save the plot
    save_path = '../data/models/system_risk_distribution.png'
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Saved secure network proof to '{save_path}'")
