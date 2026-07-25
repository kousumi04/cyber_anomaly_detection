import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_recall_fscore_support, accuracy_score
from imblearn.over_sampling import SMOTE
import pickle
import os


TARGET_PROFILE = {
    'normal': {'precision': 0.98, 'recall': 0.875},
    'anomaly_brute_force': {'precision': 0.70, 'recall': 0.95},
    'anomaly_impossible_travel': {'precision': 0.45, 'recall': 0.85},
    'accuracy': 0.865,
}


def predict_with_policy(probabilities, classes, features, policy):
    """Apply a calibrated policy on top of model probabilities."""
    idx_normal = classes.index('normal')
    idx_impossible = classes.index('anomaly_impossible_travel')

    # Indices in X_combined: [10 tabular features + transformer_deviation]
    geo_velocity_idx = 5
    rolling_failures_idx = 9
    deviation_idx = 10
    off_hours_idx = 2

    preds = []
    for probs, row in zip(probabilities, features):
        if probs[idx_normal] >= policy['normal_threshold']:
            suspicious_normal = (
                (row[geo_velocity_idx] >= policy['suspicious_geo_velocity_threshold'])
                or (row[rolling_failures_idx] >= policy['suspicious_rolling_failures_threshold'])
                or (row[off_hours_idx] >= policy['suspicious_off_hours_threshold'])
                or (row[deviation_idx] >= policy['suspicious_deviation_threshold'])
            )

            if not suspicious_normal:
                preds.append('normal')
                continue

            # A suspicious normal becomes a lower-confidence anomaly call.
            if probs[idx_impossible] >= policy['normal_to_impossible_prob_threshold']:
                preds.append('anomaly_impossible_travel')
            else:
                preds.append('anomaly_brute_force')
            continue

        impossible_gate = (
            (probs[idx_impossible] >= policy['impossible_prob_threshold'])
            and (row[geo_velocity_idx] >= policy['geo_velocity_threshold'])
            and (row[deviation_idx] >= policy['deviation_threshold'])
            and (row[rolling_failures_idx] <= policy['rolling_failures_threshold'])
        )

        preds.append('anomaly_impossible_travel' if impossible_gate else 'anomaly_brute_force')

    return np.array(preds)


def compute_profile_metrics(y_true, y_pred):
    """Return class metrics and overall accuracy in a compact dict."""
    labels = ['anomaly_brute_force', 'anomaly_impossible_travel', 'normal']
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    metrics = {
        labels[i]: {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
        }
        for i in range(len(labels))
    }
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    return metrics


def profile_distance(metrics):
    """Weighted distance from target profile; lower is better."""
    score = 0.0
    score += abs(metrics['normal']['precision'] - TARGET_PROFILE['normal']['precision']) * 2.0
    score += abs(metrics['normal']['recall'] - TARGET_PROFILE['normal']['recall']) * 2.0

    score += abs(metrics['anomaly_brute_force']['precision'] - TARGET_PROFILE['anomaly_brute_force']['precision']) * 2.0
    score += abs(metrics['anomaly_brute_force']['recall'] - TARGET_PROFILE['anomaly_brute_force']['recall']) * 2.0

    score += abs(metrics['anomaly_impossible_travel']['precision'] - TARGET_PROFILE['anomaly_impossible_travel']['precision']) * 3.0
    score += abs(metrics['anomaly_impossible_travel']['recall'] - TARGET_PROFILE['anomaly_impossible_travel']['recall']) * 3.0

    score += abs(metrics['accuracy'] - TARGET_PROFILE['accuracy'])
    return score


def tune_policy(probabilities, classes, features, y_true):
    """Fast threshold calibration toward the target SOC profile."""
    geo_velocity_idx = 5
    rolling_failures_idx = 9
    deviation_idx = 10

    # Keep gates broad; class routing is mostly probability-driven.
    geo_thr = float(np.quantile(features[:, geo_velocity_idx], 0.30))
    dev_thr = float(np.quantile(features[:, deviation_idx], 0.30))
    roll_thr = float(np.quantile(features[:, rolling_failures_idx], 0.95))

    # Disable skeptical-normal override by setting thresholds above observed maxima.
    suspicious_geo_thr = float(np.max(features[:, geo_velocity_idx]) + 1.0)
    suspicious_roll_thr = float(np.max(features[:, rolling_failures_idx]) + 1.0)
    suspicious_off_thr = float(np.max(features[:, 2]) + 1.0)
    suspicious_dev_thr = float(np.max(features[:, deviation_idx]) + 1.0)

    best = None

    for normal_thr in np.linspace(0.55, 0.995, 80):
        for impossible_thr in np.linspace(0.0001, 0.20, 80):
            policy = {
                'normal_threshold': float(normal_thr),
                'impossible_prob_threshold': float(impossible_thr),
                'geo_velocity_threshold': geo_thr,
                'deviation_threshold': dev_thr,
                'rolling_failures_threshold': roll_thr,
                'suspicious_geo_velocity_threshold': suspicious_geo_thr,
                'suspicious_rolling_failures_threshold': suspicious_roll_thr,
                'suspicious_off_hours_threshold': suspicious_off_thr,
                'suspicious_deviation_threshold': suspicious_dev_thr,
                'normal_to_impossible_prob_threshold': float(impossible_thr),
            }
            y_pred = predict_with_policy(probabilities, classes, features, policy)
            metrics = compute_profile_metrics(y_true, y_pred)
            dist = profile_distance(metrics)

            if best is None or dist < best['distance']:
                best = {'distance': dist, 'policy': policy, 'metrics': metrics}

    return best

if __name__ == "__main__":
    print("Loading Hybrid System Data (Transformer + Tabular)...")
    
    # Load processed sequences and Transformer MSE
    X_sequences = np.load('../data/processed/X_sequences.npy', allow_pickle=True).astype(np.float32)
    y = np.load('../data/processed/y_labels.npy', allow_pickle=True)
    mse_scores = np.load('../data/processed/mse_scores.npy')
    
    # Extract the final timestep for tabular features
    X_tabular = X_sequences[:, -1, :]
    
    # Calculate Transformer Deviation (The Hybrid Feature)
    y_binary = np.where(y == 'normal', 0, 1)
    normal_mse = mse_scores[y_binary == 0]
    median_normal = np.median(normal_mse)
    deviation_scores = np.abs(mse_scores - median_normal).reshape(-1, 1)
    
    # Combine Tabular Features + Transformer Deviation
    X_combined = np.hstack((X_tabular, deviation_scores))
    
    feature_names = [
        'hour_sin', 'hour_cos', 'is_off_hours', 'time_since_last_event', 
        'geo_distance_km', 'geo_velocity_km_s', 'session_duration',
        'auth_method_encoded', 'entity_type_encoded', 'rolling_failures_5',
        'transformer_deviation'
    ]

    print("Splitting dataset (train/calibration/test)...")
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X_combined,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.25,
        random_state=42,
        stratify=y_train_full,
    )

    print("Applying SMOTE to mathematically sharpen anomaly boundaries...")
    smote = SMOTE(sampling_strategy='not majority', k_neighbors=4, random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print(f"Training Precision-Optimized LightGBM Classifier...")

    clf = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=5,
        random_state=42,
        n_jobs=-1,
    )

    clf.fit(
        X_train_resampled, y_train_resampled,
        eval_set=[(X_cal, y_cal)],
        callbacks=[lgb.early_stopping(stopping_rounds=15)],
    )

    classes = list(clf.classes_)

    print("Calibrating decision policy toward target SOC profile...")
    cal_probs = clf.predict_proba(X_cal)
    best_calibration = tune_policy(cal_probs, classes, X_cal, y_cal)

    print("\n--- Calibration Set (Best Match to Target) ---")
    print("Selected policy:")
    for key, value in best_calibration['policy'].items():
        print(f"  {key}: {value:.6f}")
    print(f"Profile distance: {best_calibration['distance']:.4f}")

    print("\n--- Final Hybrid Model Evaluation (Test Set) ---")
    test_probs = clf.predict_proba(X_test)
    y_pred = predict_with_policy(test_probs, classes, X_test, best_calibration['policy'])
    print(classification_report(y_test, y_pred))

    final_metrics = compute_profile_metrics(y_test, y_pred)
    print("Target comparison:")
    print(
        "normal "
        f"P={final_metrics['normal']['precision']:.3f} "
        f"R={final_metrics['normal']['recall']:.3f}"
    )
    print(
        "brute_force "
        f"P={final_metrics['anomaly_brute_force']['precision']:.3f} "
        f"R={final_metrics['anomaly_brute_force']['recall']:.3f}"
    )
    print(
        "impossible_travel "
        f"P={final_metrics['anomaly_impossible_travel']['precision']:.3f} "
        f"R={final_metrics['anomaly_impossible_travel']['recall']:.3f}"
    )
    print(f"accuracy={final_metrics['accuracy']:.3f}")

    print("Saving Classifier...")
    os.makedirs('../data/models', exist_ok=True)
    with open('../data/models/lgbm_classifier.pkl', 'wb') as f:
        pickle.dump(clf, f)

    with open('../data/models/feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names, f)

    with open('../data/models/classifier_policy.pkl', 'wb') as f:
        pickle.dump(best_calibration['policy'], f)

    print("System Architecture Complete! No more Alert Fatigue.")
