# cyber_anomaly_detection

Project scaffold for a cyber anomaly detection pipeline.

## Structure
- `data/raw/`: generated synthetic logs
- `data/processed/`: feature-engineered sequences
- `src/`: data generation, preprocessing, models, explainability
- `dashboard/`: Streamlit UI entry point
- `notebooks/`: exploratory analysis notebook

## Next steps
1. Implement synthetic log generation in `src/data_generator.py`.
2. Build preprocessing and sequence creation in `src/preprocessor.py`.
3. Add model training and inference pipelines.
4. Connect the Streamlit dashboard to trained artifacts.
