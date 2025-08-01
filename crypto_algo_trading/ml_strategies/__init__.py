"""
Machine Learning Strategies Module for Crypto Algorithmic Trading

This module contains advanced ML-based trading strategies including:
- Random Forest Classifier
- Gradient Boosting (XGBoost/LightGBM)
- LSTM Neural Networks
- Deep Q-Network (DQN)
- Ensemble Meta-Classifier

Each strategy leverages machine learning to make daily buy/sell/hold decisions
for cryptocurrencies based on OHLCV data and engineered features.
"""

from .random_forest_strategy import RandomForestStrategy
from .gradient_boosting_strategy import GradientBoostingStrategy
from .lstm_strategy import LSTMStrategy
from .dqn_strategy import DQNStrategy
from .ensemble_meta_strategy import EnsembleMetaStrategy

__all__ = [
    'RandomForestStrategy',
    'GradientBoostingStrategy', 
    'LSTMStrategy',
    'DQNStrategy',
    'EnsembleMetaStrategy'
]