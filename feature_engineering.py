import numpy as np
import pandas as pd
import holidays
from config import *

def calculate_rsi(series, window=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1/window, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/window, adjust=False).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def add_technical_features(data):
    df = data.copy()
    
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    
    df['High_Low_Pct'] = (df['High'] - df['Low']) / df['Close']
    df['Volatility20'] = df['Log_Return'].rolling(20).std()
    
    df['MA20'] = df['Close'].rolling(20).mean()
    df['MA50'] = df['Close'].rolling(50).mean()
    df['Close/MA20'] = df['Close'] / df['MA20']
    df['Close/MA50'] = df['Close'] / df['MA50']
    
    df['RSI'] = calculate_rsi(df['Close'])
    
    exp12 = df['Close'].ewm(span=12).mean()
    exp26 = df['Close'].ewm(span=26).mean()
    df['MACD'] = exp12 - exp26
    df['MACD_signal'] = df['MACD'].ewm(span=9).mean()
    df['MACD_hist'] = df['MACD'] - df['MACD_signal']
    
    return df

def add_calendar_features(df):
    us_holidays = holidays.US()
    df['Date'] = df.index
    df['DayOfWeek'] = df.index.dayofweek
    df['Month'] = df.index.month
    df['IsMonday'] = (df['DayOfWeek'] == 0).astype(int)
    df['IsFriday'] = (df['DayOfWeek'] == 4).astype(int)
    df['IsMonthStart'] = df.index.is_month_start.astype(int)
    df['IsMonthEnd'] = df.index.is_month_end.astype(int)
    df['IsHoliday'] = df.index.to_series().apply(lambda x: x in us_holidays).astype(int)
    df = df.drop(columns=['Date'])
    return df

def add_sentiment_feature(df):
    if not USE_NEWS_SENTIMENT:
        return df
    
    print("Добавление имитации сентимента новостей...")
    np.random.seed(2025)
    base = np.random.randn(len(df)) * 0.1
    trend = np.linspace(-0.2, 0.2, len(df))  
    noise = np.random.randn(len(df)) * 0.05
    sentiment = base + trend + noise
    sentiment = np.clip(sentiment, -1, 1)
    
    df['News_Sentiment'] = sentiment
    return df

def merge_all_data(price_df, external_df, macro_df):
    print("Объединение всех данных...")
    df = price_df.copy()
    
    if not external_df.empty:
        df = df.join(external_df, how='left')
    
    if not macro_df.empty:
        df = df.join(macro_df, how='left')
    
    df = df.ffill().bfill()
    
    df = add_technical_features(df)
    
    df = add_calendar_features(df)
    
    df = add_sentiment_feature(df)
    
    return df