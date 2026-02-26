import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_data(filepath):
    df = pd.read_csv(filepath, sep=',', low_memory=False)
    
    # Combine Date and Time into a single Datetime column
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True)
    df = df.set_index('Datetime')
    df = df.drop(columns=['Date', 'Time'])
    
    # Convert to numeric (some values might be '?' in this dataset)
    df = df.replace('?', np.nan)
    df = df.apply(pd.to_numeric, errors='coerce')
    
    # Fill missing values
    df = df.ffill()
    df = df.tail(50000)  # use only last 50,000 rows — enough for good training
    return df

def scale_data(df, column='Global_active_power'):
    scaler = MinMaxScaler(feature_range=(0, 1))
    df['scaled'] = scaler.fit_transform(df[[column]])
    return df, scaler

def split_data(df, train_ratio=0.70, val_ratio=0.15):
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    return train, val, test

def create_sequences(data, seq_len=72, forecast_horizon=24):
    X, y = [], []
    for i in range(len(data) - seq_len - forecast_horizon + 1):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len:i+seq_len+forecast_horizon])
    return np.array(X), np.array(y)