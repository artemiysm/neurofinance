import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
from config import *
from data_loader import load_price_data, load_external_data, load_macro_data
from feature_engineering import merge_all_data
from utils import create_sequences_with_static, directional_accuracy
from model import build_multi_input_model, get_callbacks
from backtest import run_backtest

price_df = load_price_data()
external_df = load_external_data()
macro_df = load_macro_data()

full_df = merge_all_data(price_df, external_df, macro_df)

feature_cols = [
    'Close', 'Volume', 'Open', 'High', 'Low'
] + TECH_FEATURES + CALENDAR_FEATURES

if USE_NEWS_SENTIMENT:
    feature_cols.append('News_Sentiment')

if not macro_df.empty:
    feature_cols.extend(MACRO_FEATURES)

feature_cols.extend([f'{name}_Close' for name in EXTERNAL_TICKERS.values()])

full_df = full_df[feature_cols].dropna()
print(f"Итого признаков: {len(full_df.columns)} | Строк: {len(full_df)}")

n = len(full_df)
train_end = int(n * 0.7)
val_end = int(n * 0.85)

train_df = full_df[:train_end]
val_df = full_df[train_end:val_end]
test_df = full_df[val_end:]

print(f" Размеры: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

scaler = MinMaxScaler()
scaled_train = scaler.fit_transform(train_df)
scaled_val = scaler.transform(val_df)
scaled_test = scaler.transform(test_df)

target_scaler = MinMaxScaler()
target_scaler.fit(train_df[['Close']])

macro_indices = []
if not macro_df.empty:
    for col in MACRO_FEATURES:
        if col in full_df.columns:
            macro_indices.append(full_df.columns.get_loc(col))

print(f" Макро-индексы: {macro_indices}")

X_train_seq, X_train_static, y_train = create_sequences_with_static(
    scaled_train, SEQ_LENGTH, macro_indices
)
X_val_seq, X_val_static, y_val = create_sequences_with_static(
    scaled_val, SEQ_LENGTH, macro_indices
)
X_test_seq, X_test_static, y_test = create_sequences_with_static(
    scaled_test, SEQ_LENGTH, macro_indices
)

print(f" X_train_seq: {X_train_seq.shape}, X_train_static: {X_train_static.shape}")

model = build_multi_input_model(
    seq_shape=(X_train_seq.shape[1], X_train_seq.shape[2]),
    static_shape=X_train_static.shape[1],
    lstm_units=LSTM_UNITS,
    dropout=DROPOUT_RATE
)

print(" Модель:")
model.summary()

print("\n Обучение...")
history = model.fit(
    {'sequence_input': X_train_seq, 'static_input': X_train_static},
    y_train,
    validation_data=({'sequence_input': X_val_seq, 'static_input': X_val_static}, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=get_callbacks(),
    verbose=1
)

print("\n Прогнозирование...")
y_pred_scaled = model.predict(
    {'sequence_input': X_test_seq, 'static_input': X_test_static},
    verbose=0
)

y_pred = target_scaler.inverse_transform(y_pred_scaled).flatten()
y_true = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

pred_dates = test_df.index[SEQ_LENGTH:]

rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
mae = np.mean(np.abs(y_pred - y_true))
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
dir_acc = directional_accuracy(y_true, y_pred)

print("\n" + "="*60)
print(" РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ")
print("="*60)
print(f"RMSE:       {rmse:.2f} $")
print(f"MAE:        {mae:.2f} $")
print(f"MAPE:       {mape:.2f} %")
print(f"Направленная точность: {dir_acc:.2f} %")
print("="*60)

plt.figure(figsize=(14, 6))
plt.plot(pred_dates, y_true, label='Фактическая цена', color='steelblue', linewidth=1.5)
plt.plot(pred_dates, y_pred, label='Прогноз LSTM+Attention', color='crimson', alpha=0.8, linewidth=1.2)
plt.title(f'Прогноз цены акции {TICKER} (Multi-Input LSTM с Attention)', fontsize=14)
plt.xlabel('Дата')
plt.ylabel('Цена, $')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('lstm_forecast.png', dpi=150, bbox_inches='tight')
plt.close()
print(" График прогноза: 'lstm_forecast.png'")

bt_results = run_backtest(y_true, y_pred, pred_dates, 'backtest.png')
print("\n" + "="*50)
print(" BACKTESTING РЕЗУЛЬТАТЫ")
print("="*50)
print(f"Доходность рынка:     {bt_results['market_return']:.2%}")
print(f"Доходность стратегии: {bt_results['strategy_return']:.2%}")
print(f"Альфа:                {bt_results['alpha']:.2%}")
print(f"Sharpe (рынок):       {bt_results['sharpe_market']:.2f}")
print(f"Sharpe (стратегия):   {bt_results['sharpe_strategy']:.2f}")
print("="*50)
print(" Backtest график: 'backtest.png'")

model.save('lstm_stock_model.keras')
print("\n Модель сохранена как 'lstm_stock_model.keras'")

print("\n Анализ завершён!")