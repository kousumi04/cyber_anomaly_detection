import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import math
import os
import pickle

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculates the distance in kilometers between two points on Earth."""
    R = 6371.0 # Earth radius in kilometers
    
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

class LogPreprocessor:
    def __init__(self, sequence_length=10):
        self.sequence_length = sequence_length
        self.scaler = StandardScaler()
        self.le_auth = LabelEncoder()
        self.le_type = LabelEncoder()
        
    def feature_engineering(self, df):
        print("Extracting temporal and geospatial features...")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 1. Temporal Features
        df['hour'] = df['timestamp'].dt.hour
        df['is_off_hours'] = df['hour'].apply(lambda x: 1 if x < 7 or x > 19 else 0)
        
        # Split Geo-location
        df[['lat', 'lon']] = df['geo_location'].str.split(',', expand=True).astype(float)
        
        # Group by Entity to calculate deltas (time and distance between consecutive events)
        df = df.sort_values(by=['entity_id', 'timestamp'])
        
        df['prev_timestamp'] = df.groupby('entity_id')['timestamp'].shift(1)
        df['time_since_last_event'] = (df['timestamp'] - df['prev_timestamp']).dt.total_seconds().fillna(0)
        
        df['prev_lat'] = df.groupby('entity_id')['lat'].shift(1).fillna(df['lat'])
        df['prev_lon'] = df.groupby('entity_id')['lon'].shift(1).fillna(df['lon'])
        
        # 2. Geospatial Velocity
        # Vectorized Haversine distance
        distances = []
        for i, row in df.iterrows():
            dist = haversine_distance(row['lat'], row['lon'], row['prev_lat'], row['prev_lon'])
            distances.append(dist)
        
        df['geo_distance_km'] = distances
        
        # Add 1 to time to avoid division by zero
        df['geo_velocity_km_s'] = df['geo_distance_km'] / (df['time_since_last_event'] + 1)
        
        # 3. Categorical Encoding
        df['auth_method_encoded'] = self.le_auth.fit_transform(df['auth_method'])
        df['entity_type_encoded'] = self.le_type.fit_transform(df['entity_type'])
        
        # Select final feature set for the model
        features = [
            'hour', 'is_off_hours', 'time_since_last_event', 
            'geo_distance_km', 'geo_velocity_km_s', 'session_duration',
            'auth_method_encoded', 'entity_type_encoded'
        ]
        
        # 4. Scaling
        df[features] = self.scaler.fit_transform(df[features])
        
        return df, features

    def create_sequences(self, df, features):
        print(f"Building temporal sequences (Window Size: {self.sequence_length})...")
        X, y, labels, entity_ids = [], [], [], []
        
        for entity_id, group in df.groupby('entity_id'):
            group_features = group[features].values
            group_labels = group['label'].values
            
            # Create sliding windows
            for i in range(len(group) - self.sequence_length):
                X.append(group_features[i : i + self.sequence_length])
                # The label and entity ID correspond to the final event in the sequence
                labels.append(group_labels[i + self.sequence_length - 1])
                entity_ids.append(entity_id)
                
        return np.array(X), np.array(labels), np.array(entity_ids)

if __name__ == "__main__":
    # Ensure processed directory exists
    os.makedirs('../data/processed', exist_ok=True)
    
    print("Loading raw synthetic data...")
    raw_df = pd.read_csv('../data/raw/synthetic_access_logs.csv')
    
    preprocessor = LogPreprocessor(sequence_length=10)
    
    # 1. Engineer Features
    engineered_df, feature_cols = preprocessor.feature_engineering(raw_df)
    
    # 2. Build Sequences
    X, labels, entity_ids = preprocessor.create_sequences(engineered_df, feature_cols)
    
    print(f"\nSequence Array Shape: {X.shape}") # Should be (samples, 10, 8)
    
    # 3. Save Processed Data for Model Training
    print("Saving processed arrays...")
    np.save('../data/processed/X_sequences.npy', X)
    np.save('../data/processed/y_labels.npy', labels)
    np.save('../data/processed/entity_ids.npy', entity_ids)
    
    # Save the scalers/encoders for the inference/dashboard phase
    with open('../data/processed/preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)
        
    print("Phase 2 Complete! Data is ready for the LSTM Autoencoder.")