import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import os

def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    """Builds a single Transformer Encoder block."""
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(x, x)
    x = layers.Dropout(dropout)(x)
    res = x + inputs

    x = layers.LayerNormalization(epsilon=1e-6)(res)
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    return x + res

def build_transformer_autoencoder(sequence_length, num_features):
    """Builds a True Seq2Seq Transformer Autoencoder."""
    inputs = layers.Input(shape=(sequence_length, num_features))
    
    # 1. Positional Context
    x = layers.Conv1D(filters=32, kernel_size=3, padding="same", activation="relu")(inputs)
    
    # 2. Deep Encoder Blocks
    x = transformer_encoder(x, head_size=32, num_heads=4, ff_dim=64, dropout=0.1)
    x = transformer_encoder(x, head_size=32, num_heads=4, ff_dim=64, dropout=0.1)
    
    # 3. Sequence-Preserving Bottleneck
    # Compresses features down to 8 per timestep, forcing the model to learn relationships
    # without destroying the 10-step sequence length.
    bottleneck = layers.Dense(8, activation="relu")(x)
    
    # 4. Decoder Expansion
    x = layers.Dense(32, activation="relu")(bottleneck)
    
    # 5. Deep Decoder Blocks
    x = transformer_encoder(x, head_size=32, num_heads=4, ff_dim=64, dropout=0.1)
    
    # 6. Output
    outputs = layers.TimeDistributed(layers.Dense(num_features))(x)
    
    model = Model(inputs, outputs)
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss="mse")
    return model

if __name__ == "__main__":
    print("Loading preprocessed sequences...")
    X = np.load('../data/processed/X_sequences.npy', allow_pickle=True).astype(np.float32)
    y = np.load('../data/processed/y_labels.npy', allow_pickle=True)
    
    sequence_length = X.shape[1]
    num_features = X.shape[2]
    
    normal_indices = np.where(y == 'normal')[0]
    X_normal = X[normal_indices]
    
    split_idx = int(0.8 * len(X_normal))
    X_train, X_val = X_normal[:split_idx], X_normal[split_idx:]
    
    print(f"Training True Seq2Seq Transformer on {len(X_train)} normal sequences...")
    autoencoder = build_transformer_autoencoder(sequence_length, num_features)
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=0.0001, verbose=1)
    
    autoencoder.fit(
        X_train, X_train,
        epochs=40,
        batch_size=64,
        validation_data=(X_val, X_val),
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    print("\nCalculating reconstruction errors across ALL data...")
    X_pred = autoencoder.predict(X)
    
    mse = np.mean(np.power(X - X_pred, 2), axis=(1, 2))
    
    os.makedirs('../data/models', exist_ok=True)
    autoencoder.save('../data/models/lstm_autoencoder.keras') 
    np.save('../data/processed/mse_scores.npy', mse)
    
    print("Transformer training complete! MSE scores updated.")