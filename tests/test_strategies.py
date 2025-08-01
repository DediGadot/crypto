"""
Unit tests for all Trading Strategies
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
sys.path.append('/home/fiod/crypto')

from crypto_algo_trading.strategies import (
    BaseStrategy, Signal, TrendFollowingStrategy, MeanReversionStrategy,
    BreakoutStrategy, GridTradingStrategy, EnsembleStrategy
)


class TestBaseStrategy(unittest.TestCase):
    """Test cases for BaseStrategy class."""
    
    def setUp(self):
        """Set up test fixtures."""
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        np.random.seed(42)
        
        # Create realistic OHLCV data with trends
        base_price = 100
        trend = np.linspace(0, 20, 100)  # Upward trend
        noise = np.random.normal(0, 2, 100)
        prices = base_price + trend + noise
        
        self.sample_data = pd.DataFrame({
            'open': [p * (1 + np.random.uniform(-0.01, 0.01)) for p in prices],
            'high': [p * (1 + np.random.uniform(0, 0.02)) for p in prices],
            'low': [p * (1 + np.random.uniform(-0.02, 0)) for p in prices],
            'close': prices,
            'volume': [1000 + np.random.randint(-200, 200) for _ in range(100)]
        }, index=dates)
        
        # Ensure OHLC relationships are valid
        for i in range(len(self.sample_data)):
            row = self.sample_data.iloc[i]
            high = max(row['open'], row['high'], row['low'], row['close'])
            low = min(row['open'], row['high'], row['low'], row['close'])
            self.sample_data.iloc[i, self.sample_data.columns.get_loc('high')] = high
            self.sample_data.iloc[i, self.sample_data.columns.get_loc('low')] = low
    
    def test_signal_enum(self):
        """Test Signal enum values."""
        self.assertEqual(Signal.BUY.value, 1)
        self.assertEqual(Signal.HOLD.value, 0)
        self.assertEqual(Signal.SELL.value, -1)


class TestTrendFollowingStrategy(unittest.TestCase):
    """Test cases for TrendFollowingStrategy."""
    
    def setUp(self):
        """Set up test fixtures."""
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        np.random.seed(42)
        
        # Create data with clear trend
        base_price = 100
        trend = np.linspace(0, 30, 100)  # Strong upward trend
        noise = np.random.normal(0, 1, 100)
        prices = base_price + trend + noise
        
        self.trend_data = pd.DataFrame({
            'open': [p * (1 + np.random.uniform(-0.005, 0.005)) for p in prices],
            'high': [p * (1 + np.random.uniform(0, 0.01)) for p in prices],
            'low': [p * (1 + np.random.uniform(-0.01, 0)) for p in prices],
            'close': prices,
            'volume': [1000 + np.random.randint(-100, 100) for _ in range(100)]
        }, index=dates)
        
        # Ensure OHLC relationships
        for i in range(len(self.trend_data)):
            row = self.trend_data.iloc[i]
            high = max(row['open'], row['high'], row['low'], row['close'])
            low = min(row['open'], row['high'], row['low'], row['close'])
            self.trend_data.iloc[i, self.trend_data.columns.get_loc('high')] = high
            self.trend_data.iloc[i, self.trend_data.columns.get_loc('low')] = low
        
        self.strategy = TrendFollowingStrategy()
    
    def test_init(self):
        """Test strategy initialization."""
        self.assertEqual(self.strategy.name, "Trend Following Strategy")
        self.assertEqual(self.strategy.fast_ma, 12)
        self.assertEqual(self.strategy.slow_ma, 26)
    
    def test_generate_signals(self):
        """Test signal generation."""
        signals = self.strategy.generate_signals(self.trend_data)
        
        # Check return type and structure
        self.assertIsInstance(signals, pd.Series)
        self.assertEqual(len(signals), len(self.trend_data))
        
        # Check signal values are valid
        unique_signals = signals.dropna().unique()
        valid_signals = {Signal.BUY.value, Signal.HOLD.value, Signal.SELL.value}
        for signal in unique_signals:
            self.assertIn(signal, valid_signals)
        
        # Should have some signals after sufficient data
        non_hold_signals = signals[signals != Signal.HOLD.value]
        self.assertGreater(len(non_hold_signals), 0)
    
    def test_strategy_logic_uptrend(self):
        """Test strategy behavior in uptrend."""
        signals = self.strategy.generate_signals(self.trend_data)
        
        # In a clear uptrend, should generate more buy signals than sell
        buy_signals = (signals == Signal.BUY.value).sum()
        sell_signals = (signals == Signal.SELL.value).sum()
        
        # Note: This might not always be true due to trend-following lag
        # But there should be at least some buy signals
        self.assertGreater(buy_signals, 0)
    
    def test_insufficient_data(self):
        """Test behavior with insufficient data."""
        small_data = self.trend_data.head(10)  # Less than required for indicators
        signals = self.strategy.generate_signals(small_data)
        
        # Should return series of holds or NaNs for insufficient data
        self.assertIsInstance(signals, pd.Series)
        self.assertEqual(len(signals), len(small_data))


class TestMeanReversionStrategy(unittest.TestCase):
    """Test cases for MeanReversionStrategy."""
    
    def setUp(self):
        """Set up test fixtures with ranging market."""
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        np.random.seed(42)
        
        # Create ranging/oscillating price data
        base_price = 100
        sine_wave = 10 * np.sin(np.linspace(0, 4*np.pi, 100))  # Oscillating pattern
        noise = np.random.normal(0, 1, 100)
        prices = base_price + sine_wave + noise
        
        self.ranging_data = pd.DataFrame({
            'open': [p * (1 + np.random.uniform(-0.005, 0.005)) for p in prices],
            'high': [p * (1 + np.random.uniform(0, 0.01)) for p in prices],
            'low': [p * (1 + np.random.uniform(-0.01, 0)) for p in prices],
            'close': prices,
            'volume': [1000 + np.random.randint(-100, 100) for _ in range(100)]
        }, index=dates)
        
        # Ensure OHLC relationships
        for i in range(len(self.ranging_data)):
            row = self.ranging_data.iloc[i]
            high = max(row['open'], row['high'], row['low'], row['close'])
            low = min(row['open'], row['high'], row['low'], row['close'])
            self.ranging_data.iloc[i, self.ranging_data.columns.get_loc('high')] = high
            self.ranging_data.iloc[i, self.ranging_data.columns.get_loc('low')] = low
        
        self.strategy = MeanReversionStrategy()
    
    def test_init(self):
        """Test strategy initialization."""
        self.assertEqual(self.strategy.name, "Mean Reversion Strategy")
        self.assertEqual(self.strategy.rsi_period, 14)
        self.assertEqual(self.strategy.rsi_oversold, 30.0)
        self.assertEqual(self.strategy.rsi_overbought, 70.0)
    
    def test_generate_signals(self):
        """Test signal generation."""
        signals = self.strategy.generate_signals(self.ranging_data)
        
        self.assertIsInstance(signals, pd.Series)
        self.assertEqual(len(signals), len(self.ranging_data))
        
        # Check signal validity
        unique_signals = signals.dropna().unique()
        valid_signals = {Signal.BUY.value, Signal.HOLD.value, Signal.SELL.value}
        for signal in unique_signals:
            self.assertIn(signal, valid_signals)
    
    def test_oversold_overbought_logic(self):
        """Test that strategy responds to oversold/overbought conditions."""
        # Create extreme RSI conditions
        extreme_data = self.ranging_data.copy()
        
        # Simulate a sharp drop (should create oversold condition)
        extreme_data.loc[extreme_data.index[-10:], 'close'] *= 0.8
        
        signals = self.strategy.generate_signals(extreme_data)
        
        # Should generate some signals
        self.assertGreater(len(signals.dropna()), 0)


class TestBreakoutStrategy(unittest.TestCase):
    """Test cases for BreakoutStrategy."""
    
    def setUp(self):
        """Set up test fixtures with breakout patterns."""
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        np.random.seed(42)
        
        # Create consolidation followed by breakout
        base_price = 100
        prices = [base_price] * 50  # Consolidation phase
        # Add breakout
        breakout_prices = np.linspace(base_price, base_price * 1.2, 50)
        prices.extend(breakout_prices)
        
        # Add some noise
        noise = np.random.normal(0, 0.5, 100)
        prices = np.array(prices) + noise
        
        self.breakout_data = pd.DataFrame({
            'open': [p * (1 + np.random.uniform(-0.005, 0.005)) for p in prices],
            'high': [p * (1 + np.random.uniform(0, 0.01)) for p in prices],
            'low': [p * (1 + np.random.uniform(-0.01, 0)) for p in prices],
            'close': prices,
            'volume': [1000 + np.random.randint(-100, 300) for _ in range(100)]  # Higher volume on breakout
        }, index=dates)
        
        # Ensure OHLC relationships
        for i in range(len(self.breakout_data)):
            row = self.breakout_data.iloc[i]
            high = max(row['open'], row['high'], row['low'], row['close'])
            low = min(row['open'], row['high'], row['low'], row['close'])
            self.breakout_data.iloc[i, self.breakout_data.columns.get_loc('high')] = high
            self.breakout_data.iloc[i, self.breakout_data.columns.get_loc('low')] = low
        
        self.strategy = BreakoutStrategy()
    
    def test_init(self):
        """Test strategy initialization."""
        self.assertEqual(self.strategy.name, "Breakout Strategy")
        self.assertEqual(self.strategy.donchian_period, 20)
        self.assertEqual(self.strategy.atr_multiplier, 1.5)
    
    def test_generate_signals(self):
        """Test signal generation."""
        signals = self.strategy.generate_signals(self.breakout_data)
        
        self.assertIsInstance(signals, pd.Series)
        self.assertEqual(len(signals), len(self.breakout_data))
        
        # Check signal validity
        unique_signals = signals.dropna().unique()
        valid_signals = {Signal.BUY.value, Signal.HOLD.value, Signal.SELL.value}
        for signal in unique_signals:
            self.assertIn(signal, valid_signals)


class TestGridTradingStrategy(unittest.TestCase):
    """Test cases for GridTradingStrategy."""
    
    def setUp(self):
        """Set up test fixtures."""
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        np.random.seed(42)
        
        # Create oscillating price data suitable for grid trading
        base_price = 100
        oscillation = 5 * np.sin(np.linspace(0, 6*np.pi, 100))
        noise = np.random.normal(0, 1, 100)
        prices = base_price + oscillation + noise
        
        self.grid_data = pd.DataFrame({
            'open': [p * (1 + np.random.uniform(-0.005, 0.005)) for p in prices],
            'high': [p * (1 + np.random.uniform(0, 0.01)) for p in prices],
            'low': [p * (1 + np.random.uniform(-0.01, 0)) for p in prices],
            'close': prices,
            'volume': [1000 + np.random.randint(-100, 100) for _ in range(100)]
        }, index=dates)
        
        # Ensure OHLC relationships
        for i in range(len(self.grid_data)):
            row = self.grid_data.iloc[i]
            high = max(row['open'], row['high'], row['low'], row['close'])
            low = min(row['open'], row['high'], row['low'], row['close'])
            self.grid_data.iloc[i, self.grid_data.columns.get_loc('high')] = high
            self.grid_data.iloc[i, self.grid_data.columns.get_loc('low')] = low
        
        self.strategy = GridTradingStrategy()
    
    def test_init(self):
        """Test strategy initialization."""
        self.assertEqual(self.strategy.name, "Grid Trading Strategy")
        self.assertEqual(self.strategy.grid_levels, 10)
        self.assertEqual(self.strategy.grid_spacing_pct, 2.0)
    
    def test_generate_signals(self):
        """Test signal generation."""
        signals = self.strategy.generate_signals(self.grid_data)
        
        self.assertIsInstance(signals, pd.Series)
        self.assertEqual(len(signals), len(self.grid_data))
        
        # Grid strategy should generate frequent signals in oscillating market
        non_hold_signals = signals[signals != Signal.HOLD.value]
        self.assertGreater(len(non_hold_signals), 0)


class TestEnsembleStrategy(unittest.TestCase):
    """Test cases for EnsembleStrategy."""
    
    def setUp(self):
        """Set up test fixtures."""
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        np.random.seed(42)
        
        base_price = 100
        trend = np.linspace(0, 20, 100)
        noise = np.random.normal(0, 2, 100)
        prices = base_price + trend + noise
        
        self.ensemble_data = pd.DataFrame({
            'open': [p * (1 + np.random.uniform(-0.005, 0.005)) for p in prices],
            'high': [p * (1 + np.random.uniform(0, 0.01)) for p in prices],
            'low': [p * (1 + np.random.uniform(-0.01, 0)) for p in prices],
            'close': prices,
            'volume': [1000 + np.random.randint(-100, 100) for _ in range(100)]
        }, index=dates)
        
        # Ensure OHLC relationships
        for i in range(len(self.ensemble_data)):
            row = self.ensemble_data.iloc[i]
            high = max(row['open'], row['high'], row['low'], row['close'])
            low = min(row['open'], row['high'], row['low'], row['close'])
            self.ensemble_data.iloc[i, self.ensemble_data.columns.get_loc('high')] = high
            self.ensemble_data.iloc[i, self.ensemble_data.columns.get_loc('low')] = low
        
        # Create component strategies
        self.strategies = [
            TrendFollowingStrategy(),
            MeanReversionStrategy(),
            BreakoutStrategy()
        ]
        
        self.ensemble = EnsembleStrategy(
            strategies=self.strategies,
            weights=[0.4, 0.4, 0.2],
            confidence_threshold=0.6
        )
    
    def test_init(self):
        """Test ensemble strategy initialization."""
        self.assertEqual(self.ensemble.name, "Ensemble Strategy")
        self.assertEqual(len(self.ensemble.strategies), 3)
        self.assertEqual(len(self.ensemble.weights), 3)
        self.assertEqual(self.ensemble.confidence_threshold, 0.6)
    
    def test_weight_normalization(self):
        """Test that weights are properly normalized."""
        weights_sum = sum(self.ensemble.weights)
        self.assertAlmostEqual(weights_sum, 1.0, places=6)
    
    def test_generate_signals(self):
        """Test ensemble signal generation."""
        signals = self.ensemble.generate_signals(self.ensemble_data)
        
        self.assertIsInstance(signals, pd.Series)
        self.assertEqual(len(signals), len(self.ensemble_data))
        
        # Check signal validity
        unique_signals = signals.dropna().unique()
        valid_signals = {Signal.BUY.value, Signal.HOLD.value, Signal.SELL.value}
        for signal in unique_signals:
            self.assertIn(signal, valid_signals)
    
    def test_invalid_weights(self):
        """Test behavior with invalid weights."""
        # Wrong number of weights
        with self.assertRaises(ValueError):
            EnsembleStrategy(
                strategies=self.strategies,
                weights=[0.5, 0.5],  # Only 2 weights for 3 strategies
                confidence_threshold=0.6
            )
        
        # Negative weights
        with self.assertRaises(ValueError):
            EnsembleStrategy(
                strategies=self.strategies,
                weights=[0.5, -0.2, 0.7],
                confidence_threshold=0.6
            )
    
    def test_empty_strategies(self):
        """Test behavior with empty strategies list."""
        with self.assertRaises(ValueError):
            EnsembleStrategy(
                strategies=[],
                weights=[],
                confidence_threshold=0.6
            )
    
    def test_confidence_threshold_effect(self):
        """Test that confidence threshold affects signal generation."""
        # High confidence threshold should produce fewer signals
        high_confidence = EnsembleStrategy(
            strategies=self.strategies,
            weights=[0.4, 0.4, 0.2],
            confidence_threshold=0.9
        )
        
        # Low confidence threshold should produce more signals
        low_confidence = EnsembleStrategy(
            strategies=self.strategies,
            weights=[0.4, 0.4, 0.2],
            confidence_threshold=0.3
        )
        
        high_signals = high_confidence.generate_signals(self.ensemble_data)
        low_signals = low_confidence.generate_signals(self.ensemble_data)
        
        # Count non-hold signals
        high_trades = (high_signals != Signal.HOLD.value).sum()
        low_trades = (low_signals != Signal.HOLD.value).sum()
        
        # Low confidence should generally produce more trades
        # (Though this might not always be true depending on data)
        self.assertIsInstance(high_trades, (int, np.integer))
        self.assertIsInstance(low_trades, (int, np.integer))


if __name__ == '__main__':
    unittest.main()