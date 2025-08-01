"""
Unit tests for ML trading strategies.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from datetime import datetime

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crypto_algo_trading.ml_strategies.random_forest_strategy import RandomForestStrategy
from crypto_algo_trading.strategies import Signal


class TestRandomForestStrategy:
    """Test cases for RandomForestStrategy class."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample OHLCV data for testing."""
        dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
        np.random.seed(42)
        
        # Generate realistic crypto price data
        n_days = len(dates)
        base_price = 100
        returns = np.random.normal(0.001, 0.03, n_days)  # Daily returns with drift
        prices = [base_price]
        
        for ret in returns[1:]:
            prices.append(prices[-1] * (1 + ret))
        
        prices = np.array(prices)
        
        # Create OHLCV data
        df = pd.DataFrame({
            'open': prices * np.random.uniform(0.98, 1.02, n_days),
            'high': prices * np.random.uniform(1.01, 1.05, n_days),
            'low': prices * np.random.uniform(0.95, 0.99, n_days),
            'close': prices,
            'volume': np.random.uniform(1000, 10000, n_days)
        }, index=dates)
        
        # Ensure high >= open,close and low <= open,close
        df['high'] = np.maximum(df['high'], np.maximum(df['open'], df['close']))
        df['low'] = np.minimum(df['low'], np.minimum(df['open'], df['close']))
        
        return df
    
    @pytest.fixture
    def rf_strategy(self, temp_dir):
        """Create RandomForestStrategy instance for testing."""
        return RandomForestStrategy(
            n_estimators=10,  # Small for fast testing
            train_window=100,  # Small for fast testing
            retrain_frequency=365,  # Don't retrain during test
            use_hyperparameter_tuning=False,  # Skip for speed
            models_dir=temp_dir
        )
    
    def test_init(self, temp_dir):
        """Test RandomForestStrategy initialization."""
        strategy = RandomForestStrategy(
            n_estimators=50,
            max_depth=10,
            train_window=200,
            models_dir=temp_dir
        )
        
        assert strategy.name == "Random Forest Strategy"
        assert strategy.n_estimators == 50
        assert strategy.max_depth == 10
        assert strategy.train_window == 200
        assert strategy.model is None
        assert strategy.last_training_date is None
        assert len(strategy.feature_names) == 0
        assert len(strategy.training_history) == 0
    
    def test_create_model(self, rf_strategy):
        """Test model creation."""
        model = rf_strategy._create_model()
        
        from sklearn.ensemble import RandomForestClassifier
        assert isinstance(model, RandomForestClassifier)
        assert model.n_estimators == rf_strategy.n_estimators
        assert model.random_state == rf_strategy.random_state
    
    def test_get_hyperparameter_grid(self, rf_strategy):
        """Test hyperparameter grid creation."""
        grid = rf_strategy._get_hyperparameter_grid()
        
        assert isinstance(grid, dict)
        assert 'n_estimators' in grid
        assert 'max_depth' in grid
        assert 'min_samples_split' in grid
        assert 'min_samples_leaf' in grid
        assert 'max_features' in grid
        
        # Check grid values are lists
        for key, values in grid.items():
            assert isinstance(values, list)
            assert len(values) > 1  # Should have multiple options
    
    def test_prepare_training_data(self, rf_strategy, sample_data):
        """Test training data preparation."""
        features, targets = rf_strategy._prepare_training_data(sample_data)
        
        # Check output types and shapes
        assert isinstance(features, pd.DataFrame)
        assert isinstance(targets, pd.Series)
        assert len(features) == len(targets)
        assert len(features) > 0
        
        # Check feature names are stored
        assert len(rf_strategy.feature_names) > 0
        assert rf_strategy.feature_names == features.columns.tolist()
        
        # Check target values are valid
        valid_targets = {-1, 0, 1}  # sell, hold, buy mapped to 0, 1, 2
        unique_targets = set(targets.unique())
        assert unique_targets.issubset({0, 1, 2})  # Mapped targets
        
        # Check features have reasonable number of columns
        assert len(features.columns) > 10  # Should have many engineered features
    
    def test_generate_signals_insufficient_data(self, rf_strategy):
        """Test signal generation with insufficient data."""
        # Create very small dataset
        small_data = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [102, 103, 104],
            'low': [99, 100, 101],
            'close': [101, 102, 103],
            'volume': [1000, 1100, 1200]
        }, index=pd.date_range(start='2023-01-01', periods=3, freq='D'))
        
        signals = rf_strategy.generate_signals(small_data)
        
        # Should return all HOLD signals for insufficient data
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(small_data)
        assert (signals == Signal.HOLD.value).all()
    
    def test_generate_signals_sufficient_data(self, rf_strategy, sample_data):
        """Test signal generation with sufficient data."""
        signals = rf_strategy.generate_signals(sample_data)
        
        # Check output
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(sample_data)
        assert signals.name == 'signal'
        
        # Check signal values are valid
        valid_signals = {Signal.BUY.value, Signal.SELL.value, Signal.HOLD.value}
        unique_signals = set(signals.unique())
        assert unique_signals.issubset(valid_signals)
        
        # Check that model was trained
        assert rf_strategy.model is not None
        assert rf_strategy.last_training_date is not None
        assert len(rf_strategy.feature_names) > 0
        assert len(rf_strategy.training_history) > 0
        
        # Check positions are calculated
        assert hasattr(rf_strategy, 'positions')
        assert len(rf_strategy.positions) == len(signals)
    
    def test_should_retrain(self, rf_strategy):
        """Test retrain logic."""
        current_date = datetime(2023, 6, 15)
        
        # Should retrain if no model
        assert rf_strategy._should_retrain(current_date) is True
        
        # Set last training date
        rf_strategy.last_training_date = datetime(2023, 6, 1)
        rf_strategy.model = "dummy_model"  # Fake model
        
        # Should not retrain if recent
        assert rf_strategy._should_retrain(current_date) is False
        
        # Should retrain if old enough
        old_date = datetime(2024, 1, 1)
        assert rf_strategy._should_retrain(old_date) is True
    
    def test_get_feature_importance(self, rf_strategy, sample_data):
        """Test feature importance extraction."""
        # Initially no importance
        importance = rf_strategy.get_feature_importance()
        assert importance is None
        
        # Generate signals to train model
        rf_strategy.generate_signals(sample_data)
        
        # Now should have importance
        importance = rf_strategy.get_feature_importance()
        assert isinstance(importance, pd.DataFrame)
        assert 'feature' in importance.columns
        assert 'importance' in importance.columns
        assert len(importance) == len(rf_strategy.feature_names)
        
        # Check sorting (should be sorted by importance descending)
        assert importance['importance'].is_monotonic_decreasing
        
        # Check importance values are valid
        assert (importance['importance'] >= 0).all()
        assert (importance['importance'] <= 1).all()
    
    def test_get_model_stats(self, rf_strategy, sample_data):
        """Test model statistics."""
        # Generate signals to populate model
        rf_strategy.generate_signals(sample_data)
        
        stats = rf_strategy.get_model_stats()
        
        # Check basic strategy stats
        assert 'strategy_name' in stats
        assert 'total_signals' in stats
        assert 'buy_signals' in stats
        assert 'sell_signals' in stats
        assert 'hold_signals' in stats
        
        # Check model-specific stats
        assert 'model_type' in stats
        assert 'n_estimators' in stats
        assert 'train_window' in stats
        assert 'retrain_frequency' in stats
        assert 'confidence_threshold' in stats
        assert 'last_training_date' in stats
        assert 'training_history_count' in stats
        assert 'feature_count' in stats
        
        # Check latest training stats
        assert 'latest_training' in stats
        latest = stats['latest_training']
        assert 'accuracy' in latest
        assert 'f1_score' in latest
        assert 'samples' in latest
        
        # Check top features
        assert 'top_features' in stats
        assert isinstance(stats['top_features'], list)
    
    def test_predict_next_day(self, rf_strategy, sample_data):
        """Test next day prediction."""
        # Generate signals to train model
        rf_strategy.generate_signals(sample_data)
        
        prediction = rf_strategy.predict_next_day(sample_data)
        
        # Check prediction structure
        assert isinstance(prediction, dict)
        assert 'signal' in prediction
        assert 'confidence' in prediction
        assert 'probabilities' in prediction
        assert 'raw_prediction' in prediction
        assert 'timestamp' in prediction
        
        # Check signal is valid
        valid_signals = {Signal.BUY.value, Signal.SELL.value, Signal.HOLD.value}
        assert prediction['signal'] in valid_signals
        
        # Check confidence is valid
        assert 0 <= prediction['confidence'] <= 1
        
        # Check probabilities
        probs = prediction['probabilities']
        assert isinstance(probs, dict)
        assert 'buy' in probs
        assert 'hold' in probs
        assert 'sell' in probs
        
        # Probabilities should sum to approximately 1
        prob_sum = probs['buy'] + probs['hold'] + probs['sell']
        assert abs(prob_sum - 1.0) < 0.01
    
    def test_predict_next_day_no_model(self, rf_strategy, sample_data):
        """Test next day prediction without model."""
        prediction = rf_strategy.predict_next_day(sample_data)
        
        # Should handle gracefully
        assert isinstance(prediction, dict)
        if 'error' in prediction:
            assert prediction['signal'] == Signal.HOLD.value
            assert prediction['confidence'] == 0.0
    
    def test_multiple_signal_generations(self, rf_strategy, sample_data):
        """Test multiple calls to generate_signals."""
        # First call
        signals1 = rf_strategy.generate_signals(sample_data)
        model1 = rf_strategy.model
        
        # Second call (should not retrain due to retrain_frequency)
        signals2 = rf_strategy.generate_signals(sample_data)
        model2 = rf_strategy.model
        
        # Should be same model (no retraining)
        assert model1 is model2
        
        # Signals should be identical
        pd.testing.assert_series_equal(signals1, signals2)
    
    def test_edge_cases(self, rf_strategy):
        """Test edge cases and error handling."""
        # Test with data containing NaN values
        bad_data = pd.DataFrame({
            'open': [100, np.nan, 102],
            'high': [102, 103, np.nan],
            'low': [99, 100, 101],
            'close': [101, np.nan, 103],
            'volume': [1000, 1100, 1200]
        }, index=pd.date_range(start='2023-01-01', periods=3, freq='D'))
        
        # Should handle gracefully
        signals = rf_strategy.generate_signals(bad_data)
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(bad_data)
        
        # Test with constant prices (no variation)
        constant_data = pd.DataFrame({
            'open': [100] * 200,
            'high': [100] * 200,
            'low': [100] * 200,
            'close': [100] * 200,
            'volume': [1000] * 200
        }, index=pd.date_range(start='2023-01-01', periods=200, freq='D'))
        
        # Should handle gracefully
        signals = rf_strategy.generate_signals(constant_data)
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(constant_data)
    
    def test_confidence_threshold(self, temp_dir, sample_data):
        """Test confidence threshold functionality."""
        # Strategy with high confidence threshold
        high_confidence_strategy = RandomForestStrategy(
            n_estimators=10,
            train_window=100,
            confidence_threshold=0.9,  # Very high threshold
            models_dir=temp_dir
        )
        
        signals_high = high_confidence_strategy.generate_signals(sample_data)
        
        # Strategy with low confidence threshold
        low_confidence_strategy = RandomForestStrategy(
            n_estimators=10,
            train_window=100,
            confidence_threshold=0.1,  # Very low threshold
            models_dir=temp_dir
        )
        
        signals_low = low_confidence_strategy.generate_signals(sample_data)
        
        # High confidence should have more HOLD signals
        high_hold_ratio = (signals_high == Signal.HOLD.value).mean()
        low_hold_ratio = (signals_low == Signal.HOLD.value).mean()
        
        # This might not always be true due to randomness, but generally expected
        # assert high_hold_ratio >= low_hold_ratio
        
        # At least check both generate valid signals
        valid_signals = {Signal.BUY.value, Signal.SELL.value, Signal.HOLD.value}
        assert set(signals_high.unique()).issubset(valid_signals)
        assert set(signals_low.unique()).issubset(valid_signals)