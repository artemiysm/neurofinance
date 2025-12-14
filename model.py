import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, Concatenate, LayerNormalization,
    MultiHeadAttention, GlobalAveragePooling1D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

def build_multi_input_model(seq_shape, static_shape, lstm_units=100, dropout=0.3):
    """
    seq_shape: (seq_len, n_features)
    static_shape: (n_static_features,)
    """
    seq_input = Input(shape=seq_shape, name='sequence_input')
    static_input = Input(shape=(static_shape,), name='static_input')
    
    x = LSTM(lstm_units, return_sequences=True)(seq_input)
    x = Dropout(dropout)(x)
    
    attention = MultiHeadAttention(num_heads=4, key_dim=lstm_units)(x, x)
    x = LayerNormalization()(x + attention)  
    
    x = LSTM(lstm_units, return_sequences=False)(x)
    x = Dropout(dropout)(x)
    
    s = Dense(32, activation='relu')(static_input)
    s = Dropout(0.2)(s)
    
    combined = Concatenate()([x, s])
    combined = Dense(64, activation='relu')(combined)
    combined = Dropout(dropout)(combined)
    combined = Dense(32, activation='relu')(combined)
    
    output = Dense(1, name='output')(combined)
    
    model = Model(inputs=[seq_input, static_input], outputs=output)
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def get_callbacks():
    return [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]