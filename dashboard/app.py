import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st


st.set_page_config(page_title="Zero-Trust SOC Dashboard", layout="wide")
st.title("Zero-Trust SOC: Analyst Dashboard")
st.markdown("Ranked Alert Queue, SHAP Feature Attribution, and Entity History View.")


@st.cache_resource
def load_system():
    X_sequences = np.load('../data/processed/X_sequences.npy', allow_pickle=True).astype(np.float32)
    y = np.load('../data/processed/y_labels.npy', allow_pickle=True)
    mse_scores = np.load('../data/processed/mse_scores.npy')

    with open('../data/models/lgbm_classifier.pkl', 'rb') as f:
        clf = pickle.load(f)
    with open('../data/models/feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)

    return X_sequences, y, mse_scores, clf, feature_names


def extract_class_shap_values(shap_values, class_index):
    shap_array = np.array(shap_values)
    if isinstance(shap_values, list):
        return np.array(shap_values[class_index][0]), shap_values[class_index]
    if len(shap_array.shape) == 3:
        return shap_array[0, :, class_index], shap_array[:, :, class_index]
    return shap_array[0], shap_array


X_sequences, y, mse_scores, clf, feature_names = load_system()

X_tabular = X_sequences[:, -1, :]
y_binary = np.where(y == 'normal', 0, 1)
normal_mse = mse_scores[y_binary == 0]
median_normal = np.median(normal_mse)
deviation_scores = np.abs(mse_scores - median_normal).reshape(-1, 1)
X_combined = np.hstack((X_tabular, deviation_scores))

df_features = pd.DataFrame(X_combined, columns=feature_names)
df_features['Actual_Label'] = y

classes = list(clf.classes_)
normal_idx = classes.index('normal')
probabilities = clf.predict_proba(X_combined)
risk_scores = (1.0 - probabilities[:, normal_idx]) * 100
df_features['AI_Risk_Score'] = risk_scores
df_features['Predicted_Label'] = clf.predict(X_combined)

st.sidebar.header("SOC Alert Filters")
risk_threshold = st.sidebar.slider("Risk Score Threshold (%)", min_value=0, max_value=100, value=75, step=5)
threat_types = ['All Alerts'] + [c for c in classes if c != 'normal']
selected_threat = st.sidebar.selectbox("Filter by Predicted Threat Type", threat_types)

prediction_counts = df_features['Predicted_Label'].value_counts().rename_axis('Predicted_Label').reset_index(name='Count')
st.sidebar.caption("Full prediction set")
st.sidebar.dataframe(prediction_counts, hide_index=True, use_container_width=True)

alerts = df_features[df_features['AI_Risk_Score'] >= risk_threshold].copy()
if selected_threat != 'All Alerts':
    alerts = alerts[alerts['Predicted_Label'] == selected_threat]
alerts = alerts.sort_values(by='AI_Risk_Score', ascending=False)
st.sidebar.metric(label="Critical Alerts Triggered", value=len(alerts))

if len(alerts) > 0:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Ranked Alert Queue")
        st.dataframe(
            alerts[['AI_Risk_Score', 'Predicted_Label', 'Actual_Label', 'transformer_deviation']]
            .style.background_gradient(cmap='Reds', subset=['AI_Risk_Score']),
            use_container_width=True,
        )
        with st.expander("Top alerts by predicted class"):
            for class_name in [c for c in classes if c != 'normal']:
                class_alerts = (
                    df_features[
                        (df_features['Predicted_Label'] == class_name)
                        & (df_features['AI_Risk_Score'] >= risk_threshold)
                    ]
                    .sort_values(by='AI_Risk_Score', ascending=False)
                    .head(10)
                )
                st.caption(class_name)
                st.dataframe(
                    class_alerts[['AI_Risk_Score', 'Predicted_Label', 'Actual_Label', 'transformer_deviation']],
                    use_container_width=True,
                )

        selected_index = st.selectbox(
            "Select an Alert ID to investigate:",
            alerts.index.tolist(),
            format_func=lambda x: (
                f"Event ID: {x} | Risk: {alerts.loc[x, 'AI_Risk_Score']:.1f}% | "
                f"Predicted: {alerts.loc[x, 'Predicted_Label']}"
            ),
        )

    with col2:
        st.subheader("Explainability & Feature Attribution")

        explainer = shap.TreeExplainer(clf)
        X_explain = df_features[feature_names]
        row_to_explain = X_explain.iloc[[selected_index]]
        selected_class = alerts.loc[selected_index, 'Predicted_Label']
        selected_class_idx = classes.index(selected_class)
        shap_values = explainer.shap_values(row_to_explain)
        shap_1d, vals_to_plot = extract_class_shap_values(shap_values, selected_class_idx)

        shap_magnitudes = np.abs(shap_1d)
        top_indices = np.argsort(shap_magnitudes)[-2:][::-1]
        top_features = [feature_names[int(i)] for i in top_indices]

        st.error(
            f"Event [{selected_index}] was flagged as `{selected_class}` primarily due to "
            f"`{top_features[0]}` and `{top_features[1]}`."
        )
        small_features = [
            feature_names[int(i)]
            for i in np.where(shap_magnitudes < max(shap_magnitudes) * 0.01)[0]
        ]
        if small_features:
            st.caption(
                "Several features have minimal contribution for this specific alert: "
                + ", ".join(small_features[:6])
            )
        with st.expander("Raw SHAP values for selected alert"):
            st.dataframe(
                pd.DataFrame(
                    {
                        'Feature': feature_names,
                        'SHAP_Value': shap_1d,
                        'Abs_SHAP_Value': shap_magnitudes,
                    }
                ).sort_values(by='Abs_SHAP_Value', ascending=False),
                hide_index=True,
                use_container_width=True,
            )

        fig, ax = plt.subplots(figsize=(8, 4))
        shap.summary_plot(
            vals_to_plot,
            row_to_explain,
            plot_type="bar",
            feature_names=feature_names,
            max_display=6,
            show=False,
        )
        plt.tight_layout()
        st.pyplot(fig)

    st.divider()
    st.subheader("Entity History View (Sequence Context)")
    st.markdown("Displaying the 10-event sequence that led up to this alert.")

    historical_sequence = X_sequences[selected_index]
    original_feature_names = feature_names[:-1]
    df_history = pd.DataFrame(historical_sequence, columns=original_feature_names)
    df_history.index = [f"T-{9 - i} (Past)" if i < 9 else "T-0 (Alert Trigger)" for i in range(10)]
    st.caption(
        "entity_type_encoded is constant by design for a given entity. "
        "hour_sin/hour_cos are hour-bucket cyclical features, so repeated values mean events fell in the same hour."
    )

    def highlight_trigger(row):
        return ['background-color: #4a1515' if row.name == 'T-0 (Alert Trigger)' else '' for _ in row]

    st.dataframe(df_history.style.apply(highlight_trigger, axis=1), use_container_width=True)
else:
    st.success("No alerts above the current threshold.")
