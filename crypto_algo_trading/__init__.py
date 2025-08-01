"""
Crypto Algorithmic Trading Predictions Library

A comprehensive library for crypto algorithmic trading predictions that implements
multiple trading strategies including trend-following, mean-reversion, breakout,
and grid trading strategies using historical data.

Features:
- Data loading and preprocessing from Binance historical data
- Technical indicators calculation using TA-Lib and pandas-ta
- Multiple trading strategies implementation
- Backtesting engine with performance metrics
- Risk management and position sizing
- Ensemble prediction system
"""

__version__ = "1.0.0"
__author__ = "Senior Algorithms Engineer"
__email__ = "algo@crypto-trading.ai"

from .data_loader import DataLoader
from .indicators import TechnicalIndicators
from .strategies import (
    TrendFollowingStrategy,
    MeanReversionStrategy,
    BreakoutStrategy,
    GridTradingStrategy,
    EnsembleStrategy
)
from .backtesting import BacktestingEngine
from .risk_management import RiskManager
from .performance import PerformanceAnalyzer

__all__ = [
    'DataLoader',
    'TechnicalIndicators',
    'TrendFollowingStrategy',
    'MeanReversionStrategy',
    'BreakoutStrategy',
    'GridTradingStrategy',
    'EnsembleStrategy',
    'BacktestingEngine',
    'RiskManager',
    'PerformanceAnalyzer'
]