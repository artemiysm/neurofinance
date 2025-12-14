import yfinance as yf  
import pandas as pd
from pandas_datareader import data as fred_reader
from config import *
from utils import ensure_no_multiindex, safe_download
import warnings
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore')

def load_price_data():
    print(" Загрузка основных данных")
    data = yf.download(TICKER, start=START_DATE, end=END_DATE, auto_adjust=True)
    data = ensure_no_multiindex(data)
    data = data[~data.index.duplicated(keep='first')].sort_index()
    print(f" Загружено {len(data)} строк для {TICKER}")
    return data[['Open', 'High', 'Low', 'Close', 'Volume']]

def load_external_data():
    print("Загрузка внешних активов...")
    external_dfs = []
    for ticker, name in EXTERNAL_TICKERS.items():
        df = safe_download(ticker, START_DATE, END_DATE, name)
        if not df.empty:
            external_dfs.append(df)
    if external_dfs:
        return pd.concat(external_dfs, axis=1)
    return pd.DataFrame()

def load_macro_data():
    if not USE_FRED or not FRED_API_KEY:
        print("Пропуск FRED (USE_FRED=False или нет API-ключа)")
        return pd.DataFrame()
    
    print("Загрузка макроданных из FRED...")
    macro_dfs = []
    for code, name in FRED_SERIES.items():
        try:
            series = fred_reader.DataReader(code, 'fred', START_DATE, END_DATE, api_key=FRED_API_KEY)
            if not series.empty and code in series.columns:
                macro_dfs.append(series[code].rename(name))
        except Exception as e:
            print(f"FRED {code}: {e}")
    
    if not macro_dfs:
        return pd.DataFrame()
    
    macro_df = pd.concat(macro_dfs, axis=1)
    macro_df = macro_df.resample('D').ffill()
    macro_df = macro_df.ffill().bfill()
    return macro_df