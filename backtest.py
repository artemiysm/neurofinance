import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def run_backtest(actual_prices, predicted_prices, dates, save_path='backtest.png'):
# если прогноз выше цены рынка покупка
    results = pd.DataFrame({
        'Actual': actual_prices,
        'Predicted': predicted_prices
    }, index=dates)
    
# Сегодняшняя цена = предыдущий 
    results['Price_Today'] = results['Actual'].shift(1)
    results['Signal'] = np.where(results['Predicted'] > results['Price_Today'], 1, -1)
    results = results.dropna()
    
# Доходность
    results['Actual_Return'] = results['Actual'].pct_change()
    results['Strategy_Return'] = results['Signal'].shift(1) * results['Actual_Return']
    results = results.dropna()
    
# Кумулятивная доходность
    results['Cum_Market'] = (1 + results['Actual_Return']).cumprod()
    results['Cum_Strategy'] = (1 + results['Strategy_Return']).cumprod()
    
# Итоги
    market_ret = results['Cum_Market'].iloc[-1] - 1
    strat_ret = results['Cum_Strategy'].iloc[-1] - 1
    alpha = strat_ret - market_ret
    
    plt.figure(figsize=(12, 5))
    plt.plot(results.index, results['Cum_Market'], label='Buy & Hold', color='gray', linewidth=1.5)
    plt.plot(results.index, results['Cum_Strategy'], label='LSTM Strategy', color='green', linewidth=2.5)
    plt.title('Backtest: Cumulative Returns')
    plt.ylabel('Capital Growth (from 1.0)')
    plt.xlabel('Date')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return {
        'market_return': market_ret,
        'strategy_return': strat_ret,
        'alpha': alpha,
        'sharpe_market': (results['Actual_Return'].mean() / results['Actual_Return'].std()) * np.sqrt(252),
        'sharpe_strategy': (results['Strategy_Return'].mean() / results['Strategy_Return'].std()) * np.sqrt(252),
        'results_df': results
    }