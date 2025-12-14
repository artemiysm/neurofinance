import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
def ensure_no_multiindex(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    return df

def safe_download(ticker, start, end, name):
    try:
        data = yf.download(ticker, start=start, end=end, auto_adjust=True)
        data = ensure_no_multiindex(data)
        if 'Close' in data.columns:
            return data[['Close']].rename(columns={'Close': f'{name}_Close'})
        else:
            print(f"'{name}' не содержит 'Close'")
            return pd.DataFrame()
    except Exception as e:
        print(f" Ошибка загрузки {name} ({ticker}): {e}")
        return pd.DataFrame()

def create_sequences_with_static(X_scaled, seq_len, macro_col_indices, target_col_index=0):
    X_seq, X_static, y = [], [], []
    for i in range(seq_len, len(X_scaled)):
        X_seq.append(X_scaled[i - seq_len:i])                    
        X_static.append(X_scaled[i - 1, macro_col_indices])      
        y.append(X_scaled[i, target_col_index])
    return np.array(X_seq), np.array(X_static), np.array(y)

def directional_accuracy(y_true, y_pred):
    actual_dir = np.sign(np.diff(y_true))
    pred_dir = np.sign(np.diff(y_pred))
    return np.mean(actual_dir == pred_dir) * 100