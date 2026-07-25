import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix

if __name__ == "__main__":
    print("Loading Transformer Reconstruction Errors...")
    y = np.load('../data/processed/y_labels.npy', allow_pickle=True)
    mse_scores = np.load('../data/processed/mse_scores.npy')
    
    y_binary = np.where(y == 'normal', 0, 1)
    
    # 1. Establish the "Center" of Normal Behavior
    normal_mse = mse_scores[y_binary == 0]
    median_normal = np.median(normal_mse)
    
    # 2. THE FIX: Calculate absolute deviation. 
    # This catches BOTH low-error Brute Force AND high-error Impossible Travel.
    deviation_scores = np.abs(mse_scores - median_normal)
    
    # 3. Evaluate based on Deviation, not raw MSE
    fpr, tpr, _ = roc_curve(y_binary, deviation_scores)
    roc_auc = auc(fpr, tpr)
    
    print(f"\n--- Transformer Deviation Evaluation ---")
    print(f"ROC-AUC Score: {roc_auc:.4f} (Massive improvement expected)")
    
    # Alert threshold at the 99th percentile of NORMAL deviation
    normal_deviations = deviation_scores[y_binary == 0]
    alert_threshold = np.percentile(normal_deviations, 99)
    print(f"\nAlert Threshold (99th Percentile Deviation): {alert_threshold:.6f}")
    
    y_pred = (deviation_scores > alert_threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_binary, y_pred).ravel()
    fpr_rate = fp / (fp + tn)
    recall = tp / (tp + fn)
    
    print(f"False Positive Rate (FPR): {fpr_rate:.4f} (Target is < 0.01)")
    print(f"True Anomaly Detection Rate (Recall): {recall:.4f}")
    
    # 4. Generate the new, corrected plot
    print("\nGenerating Deviation Plot...")
    plt.figure(figsize=(10, 6))
    
    anomaly_deviations = deviation_scores[y_binary == 1]
    
    plt.hist(np.log1p(normal_deviations), bins=50, alpha=0.6, color='blue', label='Normal Behavior', density=True)
    plt.hist(np.log1p(anomaly_deviations), bins=50, alpha=0.6, color='red', label='Anomalies', density=True)
    
    plt.axvline(np.log1p(alert_threshold), color='black', linestyle='dashed', linewidth=2, label='Alert Threshold (Top 1%)')
    
    plt.title("Transformer Performance: Absolute Deviation from Normal Baseline")
    plt.xlabel("Log(1 + Absolute Deviation from Median MSE)")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig('../data/models/mse_distribution.png', bbox_inches='tight')
    print("Saved plot to 'data/models/mse_distribution.png'")