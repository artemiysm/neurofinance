import os
from dotenv import load_dotenv

dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
_ = load_dotenv(dotenv_path, override=True)

FRED_API_KEY = os.getenv('FRED_API_KEY', None)

print(f"FRED_API_KEY loaded: {'Успешно' if FRED_API_KEY else 'Не загрузился'}")
if FRED_API_KEY:
    print(f"   Key length: {len(FRED_API_KEY)} (should be ~32)")
else:
    print("Подсказка: создайте файл .env с FRED_API_KEY=ключ")
TICKER = 'AAPL'
START_DATE = '2015-01-01'
END_DATE = '2025-12-10'  #Выбрать сегоднешнюю дату для проверки

SEQ_LENGTH = 60
LSTM_UNITS = 100
DROPOUT_RATE = 0.3
EPOCHS = 100
BATCH_SIZE = 32

# Внешние данные 
USE_FRED = True 
USE_NEWS_SENTIMENT = True  # имитация
FRED_API_KEY = os.getenv('FRED_API_KEY', None)

EXTERNAL_TICKERS = {
    '^GSPC': 'SP500',
    '^VIX': 'VIX',
    'GC=F': 'Gold',
    'CL=F': 'Oil',
    'DX-Y.NYB': 'USD_Index',
}

FRED_SERIES = {
    'DFF': 'Fed_Funds_Rate',
    'UNRATE': 'Unemployment_Rate',
    'CPIAUCSL': 'CPI',  
    'UMCSENT': 'Consumer_Sentiment',
}

# теханализ
TECH_FEATURES = [
    'Log_Return', 'High_Low_Pct', 'Volatility20',
    'MA20', 'MA50', 'Close/MA20', 'Close/MA50',
    'RSI', 'MACD', 'MACD_signal', 'MACD_hist'
]

MACRO_FEATURES = list(FRED_SERIES.values())

CALENDAR_FEATURES = [
    'DayOfWeek', 'Month', 'IsMonday', 'IsFriday',
    'IsMonthStart', 'IsMonthEnd'
]