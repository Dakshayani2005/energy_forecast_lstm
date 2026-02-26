import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from src.preprocess import load_data, scale_data, split_data, create_sequences
from src.model import build_lstm_model

SEQ_LEN = 72
FORECAST_HORIZON = 24
EPOCHS = 50
BATCH_SIZE = 256      

def train():
    df = load_data('data/energy_consumption.csv')  # fixed filename
    df, scaler = scale_data(df, column='Global_active_power')  # fixed column name

    train, val, test = split_data(df)

    X_train, y_train = create_sequences(train['scaled'].values, SEQ_LEN, FORECAST_HORIZON)
    X_val, y_val     = create_sequences(val['scaled'].values, SEQ_LEN, FORECAST_HORIZON)

    X_train = X_train.reshape(-1, SEQ_LEN, 1)
    X_val   = X_val.reshape(-1, SEQ_LEN, 1)

    model = build_lstm_model(SEQ_LEN, FORECAST_HORIZON)

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ModelCheckpoint('models/lstm_model.h5', save_best_only=True)
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks
    )

    print("\n✅ Training Complete! Model saved to models/lstm_model.h5")
    return model, scaler, history

if __name__ == '__main__':
    train()