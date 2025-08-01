# Crypto Algorithmic Trading Library

A comprehensive Python library for cryptocurrency algorithmic trading that implements multiple trading strategies with advanced technical analysis, risk management, and performance evaluation capabilities.

## Features

- **Advanced Data Loading**: Load and process Binance historical cryptocurrency data
- **Technical Indicators**: 50+ technical indicators using TA-Lib and pandas-ta
- **Multiple Trading Strategies**:
  - Trend-Following (Momentum) Strategy
  - Mean-Reversion (Range-Bound) Strategy
  - Breakout and Momentum Strategy
  - Grid Trading Strategy
  - Ensemble Strategy (combines multiple strategies)
- **Risk Management**: Advanced position sizing, stop-loss management, and portfolio risk controls
- **Backtesting Engine**: Realistic simulation with transaction costs, slippage, and performance metrics
- **Performance Analysis**: Comprehensive performance evaluation with 20+ metrics
- **Real-time Ready**: Designed for live trading deployment

## Installation

### Prerequisites

```bash
# Install TA-Lib (required for technical indicators)
# On Ubuntu/Debian:
sudo apt-get install libta-lib-dev

# On macOS:
brew install ta-lib

# On Windows: Download from https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib
```

### Install Python Dependencies

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn
pip install TA-Lib pandas-ta
```

### Install the Library

```bash
# Clone or download the library
git clone <repository-url>
cd crypto_algo_trading

# Install in development mode
pip install -e .
```

## Quick Start

```python
from crypto_algo_trading import (
    DataLoader, TechnicalIndicators, TrendFollowingStrategy, 
    BacktestingEngine, PerformanceAnalyzer
)

# 1. Load historical data
data_loader = DataLoader("binance_historical_data/json")
btc_data = data_loader.load_symbol_data("BTCUSDT")

# 2. Initialize strategy
strategy = TrendFollowingStrategy(
    fast_ma=12,
    slow_ma=26,
    rsi_overbought=70.0,
    rsi_oversold=30.0
)

# 3. Run backtest
backtest_engine = BacktestingEngine(initial_capital=100000.0)
results = backtest_engine.run_backtest(btc_data, strategy)

# 4. Analyze performance
performance_analyzer = PerformanceAnalyzer()
report = performance_analyzer.generate_performance_report(results)

print(f"Total Return: {results['performance_metrics']['total_return']*100:.2f}%")
print(f"Sharpe Ratio: {results['performance_metrics']['sharpe_ratio']:.2f}")
```

## Library Components

### 1. DataLoader

Handles loading and preprocessing of Binance historical data:

```python
from crypto_algo_trading import DataLoader

loader = DataLoader("binance_historical_data/json")
symbols = loader.get_available_symbols()
btc_data = loader.load_symbol_data("BTCUSDT")
```

### 2. TechnicalIndicators

Calculates 50+ technical indicators:

```python
from crypto_algo_trading import TechnicalIndicators

indicators = TechnicalIndicators(data)

# Trend indicators
sma_20 = indicators.sma(20)
ema_12 = indicators.ema(12)

# Momentum indicators
rsi = indicators.rsi(14)
macd, signal, histogram = indicators.macd()

# Volatility indicators
bb_upper, bb_middle, bb_lower = indicators.bbands()
atr = indicators.atr()

# Volume indicators
obv = indicators.obv()
```

### 3. Trading Strategies

#### Trend-Following Strategy
Captures sustained market moves using moving averages, MACD, and ADX:

```python
from crypto_algo_trading import TrendFollowingStrategy

strategy = TrendFollowingStrategy(
    fast_ma=12,
    slow_ma=26,
    adx_threshold=25.0,
    rsi_overbought=70.0,
    rsi_oversold=30.0
)
```

#### Mean-Reversion Strategy
Trades on price reversions using RSI, Bollinger Bands, and oscillators:

```python
from crypto_algo_trading import MeanReversionStrategy

strategy = MeanReversionStrategy(
    rsi_period=14,
    rsi_oversold=30.0,
    rsi_overbought=70.0,
    bb_period=20,
    bb_std=2.0
)
```

#### Breakout Strategy
Captures explosive moves when prices break out of consolidation:

```python
from crypto_algo_trading import BreakoutStrategy

strategy = BreakoutStrategy(
    donchian_period=20,
    atr_multiplier=1.5,
    volume_multiplier=1.5,
    rsi_breakout_threshold=60.0
)
```

#### Grid Trading Strategy
Profits from oscillations within a price range:

```python
from crypto_algo_trading import GridTradingStrategy

strategy = GridTradingStrategy(
    grid_levels=10,
    grid_spacing_pct=2.0,
    base_price_method='sma',
    base_price_period=20
)
```

#### Ensemble Strategy
Combines multiple strategies with weighted voting:

```python
from crypto_algo_trading import EnsembleStrategy

strategies = [trend_strategy, mean_reversion_strategy, breakout_strategy]
ensemble = EnsembleStrategy(
    strategies=strategies,
    weights=[0.4, 0.4, 0.2],
    confidence_threshold=0.6
)
```

### 4. Risk Management

Advanced risk management with position sizing and portfolio controls:

```python
from crypto_algo_trading import RiskManager
from crypto_algo_trading.risk_management import RiskLevel

risk_manager = RiskManager(
    risk_level=RiskLevel.MODERATE,
    initial_capital=100000.0
)

# Calculate position size
position_info = risk_manager.calculate_position_size(
    df=data,
    entry_price=current_price,
    signal_strength=0.8
)

# Calculate stop loss and take profit
sl_tp = risk_manager.calculate_stop_loss_take_profit(
    df=data,
    entry_price=current_price,
    direction='long'
)
```

### 5. Backtesting Engine

Realistic backtesting with transaction costs and slippage:

```python
from crypto_algo_trading import BacktestingEngine

engine = BacktestingEngine(
    initial_capital=100000.0,
    commission_rate=0.001,    # 0.1% commission
    slippage_rate=0.0005,     # 0.05% slippage
    max_position_size=0.2,    # 20% max position
    risk_free_rate=0.02       # 2% risk-free rate
)

results = engine.run_backtest(data, strategy, start_date, end_date)
```

### 6. Performance Analysis

Comprehensive performance evaluation:

```python
from crypto_algo_trading import PerformanceAnalyzer

analyzer = PerformanceAnalyzer(risk_free_rate=0.02)

# Generate comprehensive report
report = analyzer.generate_performance_report(backtest_results)

# Compare multiple strategies
comparison = analyzer.compare_strategies(strategy_results)

# Analyze trades
trade_analysis = analyzer.analyze_trades(trade_history)
```

## Performance Metrics

The library calculates 20+ performance metrics:

- **Return Metrics**: Total return, annualized return, CAGR
- **Risk Metrics**: Volatility, maximum drawdown, VaR, Expected Shortfall
- **Risk-Adjusted Metrics**: Sharpe ratio, Sortino ratio, Calmar ratio
- **Trade Metrics**: Win rate, profit factor, average win/loss
- **Distribution Metrics**: Skewness, kurtosis
- **Benchmark Metrics**: Alpha, beta, correlation, information ratio

## Advanced Features

### Custom Indicators
Create custom technical indicators:

```python
class CustomIndicator(TechnicalIndicators):
    def custom_oscillator(self, period=14):
        # Your custom indicator logic
        return custom_values
```

### Strategy Optimization
Optimize strategy parameters:

```python
# Grid search for optimal parameters
best_params = optimize_strategy_parameters(
    strategy_class=TrendFollowingStrategy,
    data=btc_data,
    param_grid={
        'fast_ma': [10, 12, 15],
        'slow_ma': [26, 30, 35],
        'rsi_period': [14, 21]
    }
)
```

### Live Trading Integration
Ready for live trading deployment:

```python
# Example live trading setup
class LiveTradingBot:
    def __init__(self, strategy, risk_manager, exchange_api):
        self.strategy = strategy
        self.risk_manager = risk_manager
        self.exchange = exchange_api
    
    def execute_signals(self, data):
        signals = self.strategy.generate_signals(data)
        # Execute trades via exchange API
```

## Data Requirements

The library expects Binance historical data in JSON format with OHLCV structure:

```json
{
  "symbol": "BTCUSDT",
  "klines_data": [
    [timestamp, open, high, low, close, volume, close_time, quote_volume, num_trades, taker_buy_volume, taker_buy_quote_volume, ignore]
  ]
}
```

## Examples

See `example_usage.py` for a comprehensive demonstration of all library features.

## Testing

Run the test suite:

```bash
python -m pytest tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Disclaimer

This library is for educational and research purposes. Cryptocurrency trading involves substantial risk. Never trade with money you cannot afford to lose. Past performance does not guarantee future results.

## Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review the example code

## Roadmap

- [ ] Additional trading strategies (Pairs trading, Statistical arbitrage)
- [ ] Machine learning integration (ML-based signal generation)
- [ ] Real-time data feeds integration
- [ ] Web dashboard for strategy monitoring
- [ ] Portfolio optimization algorithms
- [ ] Cryptocurrency futures support
- [ ] Multi-exchange support
- [ ] Advanced risk models (Monte Carlo simulation)

---

**Happy Trading! 🚀**