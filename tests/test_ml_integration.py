"""
Integration tests for ML trading strategies.

These tests verify that all components work together correctly
and that the ML strategies integrate properly with the existing
trading framework.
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
from crypto_algo_trading.ml_strategies.gradient_boosting_strategy import GradientBoostingStrategy
from crypto_algo_trading.backtesting import Backtester
from crypto_algo_trading.strategies import Signal
from crypto_algo_trading.risk_management import RiskManager
from crypto_algo_trading.performance import PerformanceAnalyzer


class TestMLStrategiesIntegration:
    """Integration tests for ML trading strategies."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_data(self):
        """Create realistic sample crypto data for testing."""
        dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
        np.random.seed(42)
        
        # Generate realistic crypto price data with trends and volatility
        n_days = len(dates)
        base_price = 50000  # Starting at $50k like Bitcoin
        
        # Create trending periods
        trend_changes = np.random.choice(range(n_days), size=5, replace=False)
        trend_changes = np.sort(trend_changes)
        
        prices = [base_price]
        current_trend = 0.001  # Daily trend
        
        for i in range(1, n_days):
            # Change trend at trend change points
            if i in trend_changes:
                current_trend = np.random.normal(0, 0.002)  # New trend
            
            # Daily return with trend and volatility
            daily_return = current_trend + np.random.normal(0, 0.03)
            new_price = prices[-1] * (1 + daily_return)
            prices.append(max(new_price, 1000))  # Minimum price floor
        
        prices = np.array(prices)
        
        # Create OHLCV data with realistic intraday movements
        df = pd.DataFrame({
            'open': prices * np.random.uniform(0.995, 1.005, n_days),
            'high': prices * np.random.uniform(1.005, 1.025, n_days),
            'low': prices * np.random.uniform(0.975, 0.995, n_days),
            'close': prices,
            'volume': np.random.lognormal(15, 1, n_days)  # Realistic volume distribution
        }, index=dates)
        
        # Ensure OHLC relationships are valid
        df['high'] = np.maximum(df['high'], np.maximum(df['open'], df['close']))
        df['low'] = np.minimum(df['low'], np.minimum(df['open'], df['close']))
        
        return df
    
    @pytest.fixture
    def rf_strategy(self, temp_dir):
        """Create RandomForestStrategy for testing."""
        return RandomForestStrategy(
            n_estimators=20,  # Small for fast testing
            train_window=150,
            retrain_frequency=365,  # Don't retrain during test
            confidence_threshold=0.3,  # Lower threshold for more signals
            use_hyperparameter_tuning=False,
            models_dir=os.path.join(temp_dir, "rf")
        )
    
    @pytest.fixture
    def gb_strategy(self, temp_dir):
        """Create GradientBoostingStrategy for testing."""
        try:
            return GradientBoostingStrategy(
                boosting_algorithm='xgboost',
                n_estimators=20,
                train_window=150,
                retrain_frequency=365,
                confidence_threshold=0.3,
                use_hyperparameter_tuning=False,
                models_dir=os.path.join(temp_dir, "gb")
            )
        except ImportError:
            pytest.skip("XGBoost not available")
    
    def test_ml_strategy_with_backtester(self, rf_strategy, sample_data):
        """Test ML strategy integration with backtesting framework."""
        # Create backtester
        backtester = Backtester(
            initial_balance=10000,
            commission=0.001
        )
        
        # Run backtest
        results = backtester.run_backtest(rf_strategy, sample_data)
        
        # Check results structure
        assert isinstance(results, dict)
        assert 'trades' in results
        assert 'performance' in results
        assert 'portfolio_value' in results
        
        # Check trades DataFrame
        trades_df = results['trades']
        assert isinstance(trades_df, pd.DataFrame)
        if len(trades_df) > 0:
            required_cols = ['timestamp', 'action', 'price', 'quantity', 'value', 'commission']
            for col in required_cols:
                assert col in trades_df.columns
        
        # Check performance metrics
        performance = results['performance']
        assert isinstance(performance, dict)
        assert 'total_return' in performance
        assert 'sharpe_ratio' in performance
        assert 'max_drawdown' in performance
        assert 'total_trades' in performance
        
        # Check portfolio value series
        portfolio_value = results['portfolio_value']
        assert isinstance(portfolio_value, pd.Series)
        assert len(portfolio_value) == len(sample_data)
        assert portfolio_value.iloc[0] == 10000  # Initial balance
    
    def test_ml_strategy_with_risk_management(self, rf_strategy, sample_data):
        """Test ML strategy integration with risk management."""
        # Create risk manager
        risk_manager = RiskManager(
            max_position_size=0.5,  # 50% max position
            stop_loss=0.05,  # 5% stop loss
            take_profit=0.10,  # 10% take profit
            max_daily_loss=0.02  # 2% max daily loss
        )
        
        # Generate signals
        signals = rf_strategy.generate_signals(sample_data)
        
        # Apply risk management
        risk_adjusted_signals = risk_manager.apply_risk_rules(
            signals, sample_data, initial_balance=10000
        )
        
        # Check that risk management was applied
        assert isinstance(risk_adjusted_signals, pd.Series)
        assert len(risk_adjusted_signals) == len(signals)
        
        # Risk-adjusted signals should have same or fewer buy/sell signals
        original_trades = (signals != Signal.HOLD.value).sum()
        risk_adjusted_trades = (risk_adjusted_signals != Signal.HOLD.value).sum()
        assert risk_adjusted_trades <= original_trades
    
    def test_ml_strategy_performance_analysis(self, rf_strategy, sample_data):
        """Test ML strategy integration with performance analysis."""
        # Generate signals and run backtest
        backtester = Backtester(initial_balance=10000, commission=0.001)
        results = backtester.run_backtest(rf_strategy, sample_data)
        
        # Analyze performance
        analyzer = PerformanceAnalyzer()
        
        # Test portfolio analysis
        portfolio_metrics = analyzer.calculate_portfolio_metrics(
            results['portfolio_value'], 
            benchmark=sample_data['close']
        )
        
        assert isinstance(portfolio_metrics, dict)
        assert 'total_return' in portfolio_metrics
        assert 'volatility' in portfolio_metrics
        assert 'sharpe_ratio' in portfolio_metrics
        assert 'max_drawdown' in portfolio_metrics
        assert 'calmar_ratio' in portfolio_metrics
        
        # Test trades analysis
        if len(results['trades']) > 0:
            trade_metrics = analyzer.calculate_trade_metrics(results['trades'])
            
            assert isinstance(trade_metrics, dict)
            assert 'total_trades' in trade_metrics
            assert 'winning_trades' in trade_metrics
            assert 'losing_trades' in trade_metrics
            assert 'win_rate' in trade_metrics
            assert 'avg_win' in trade_metrics
            assert 'avg_loss' in trade_metrics
    
    def test_multiple_ml_strategies_comparison(self, rf_strategy, sample_data, temp_dir):
        """Test comparison of multiple ML strategies."""
        try:
            # Create second strategy
            gb_strategy = GradientBoostingStrategy(
                boosting_algorithm='xgboost',
                n_estimators=20,
                train_window=150,
                confidence_threshold=0.3,
                use_hyperparameter_tuning=False,
                models_dir=os.path.join(temp_dir, "gb_comp")
            )
            
            strategies = [rf_strategy, gb_strategy]
            
        except ImportError:
            # Skip if XGBoost not available
            strategies = [rf_strategy]
        
        # Run backtests for all strategies
        backtester = Backtester(initial_balance=10000, commission=0.001)
        results = {}
        
        for strategy in strategies:
            strategy_results = backtester.run_backtest(strategy, sample_data)
            results[strategy.name] = strategy_results
        
        # Compare performance
        performance_comparison = {}
        for name, result in results.items():
            performance_comparison[name] = result['performance']
        
        # Check that we can compare strategies
        assert len(performance_comparison) >= 1
        
        for name, perf in performance_comparison.items():
            assert 'total_return' in perf
            assert 'sharpe_ratio' in perf
            assert 'max_drawdown' in perf
            assert isinstance(perf['total_return'], (int, float))
            assert isinstance(perf['sharpe_ratio'], (int, float))
            assert isinstance(perf['max_drawdown'], (int, float))
    
    def test_ml_strategy_signal_consistency(self, rf_strategy, sample_data):
        """Test that ML strategy generates consistent signals."""
        # Generate signals multiple times
        signals1 = rf_strategy.generate_signals(sample_data)
        signals2 = rf_strategy.generate_signals(sample_data)
        
        # Should be identical since model shouldn't retrain
        pd.testing.assert_series_equal(signals1, signals2)
        
        # Check signal properties
        assert isinstance(signals1, pd.Series)
        assert len(signals1) == len(sample_data)
        assert signals1.name == 'signal'
        
        # Check signal distribution
        signal_counts = signals1.value_counts()
        valid_signals = {Signal.BUY.value, Signal.SELL.value, Signal.HOLD.value}
        assert set(signal_counts.index).issubset(valid_signals)
        
        # Should have some variety in signals (not all the same)
        # This might fail occasionally due to randomness, but generally should pass
        assert len(signal_counts) > 1  # At least 2 different signal types
    
    def test_ml_strategy_feature_engineering_integration(self, rf_strategy, sample_data):
        """Test integration of ML strategy with feature engineering."""
        # Generate signals to trigger feature engineering
        signals = rf_strategy.generate_signals(sample_data)
        
        # Check that feature engineering worked
        assert len(rf_strategy.feature_names) > 0
        
        # Feature names should be reasonable
        feature_names = rf_strategy.feature_names
        
        # Should have various types of features
        feature_types = {
            'price': any('price' in name.lower() for name in feature_names),
            'volume': any('volume' in name.lower() for name in feature_names),
            'technical': any(name.startswith(('sma_', 'ema_', 'rsi_')) for name in feature_names),
            'momentum': any('momentum' in name.lower() for name in feature_names),
            'volatility': any('volatility' in name.lower() for name in feature_names)
        }
        
        # Should have at least some of these feature types
        assert sum(feature_types.values()) >= 3
    
    def test_ml_strategy_model_persistence(self, rf_strategy, sample_data, temp_dir):
        """Test ML strategy model persistence and loading."""
        # Generate signals to train and save model
        signals1 = rf_strategy.generate_signals(sample_data)
        
        # Check that model was saved
        assert rf_strategy.model is not None
        assert len(rf_strategy.training_history) > 0
        
        # Create new strategy instance
        rf_strategy2 = RandomForestStrategy(
            n_estimators=20,
            train_window=150,
            retrain_frequency=365,
            confidence_threshold=0.3,
            models_dir=os.path.join(temp_dir, "rf")  # Same directory
        )
        
        # Force it to load existing model
        rf_strategy2.model = rf_strategy2._load_best_model()
        rf_strategy2.feature_engineer = rf_strategy.feature_engineer  # Share feature engineering
        
        if rf_strategy2.model is not None:
            # Generate signals with loaded model
            signals2 = rf_strategy2.generate_signals(sample_data)
            
            # Should be similar (might not be identical due to different random states)
            assert isinstance(signals2, pd.Series)
            assert len(signals2) == len(signals1)
    
    def test_ml_strategy_error_handling(self, rf_strategy):
        """Test ML strategy error handling with problematic data."""
        # Test with data containing NaN values
        bad_data = pd.DataFrame({
            'open': [100, np.nan, 102, 103, np.nan],
            'high': [102, 103, np.nan, 105, 106],
            'low': [99, 100, 101, np.nan, 104],
            'close': [101, np.nan, 103, 104, 105],
            'volume': [1000, 1100, np.nan, 1300, 1400]
        }, index=pd.date_range(start='2023-01-01', periods=5, freq='D'))
        
        # Should handle gracefully
        signals = rf_strategy.generate_signals(bad_data)
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(bad_data)
        assert (signals == Signal.HOLD.value).all()  # Should default to HOLD
        
        # Test with insufficient data
        tiny_data = pd.DataFrame({
            'open': [100, 101],
            'high': [102, 103],
            'low': [99, 100],
            'close': [101, 102],
            'volume': [1000, 1100]
        }, index=pd.date_range(start='2023-01-01', periods=2, freq='D'))
        
        signals = rf_strategy.generate_signals(tiny_data)
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(tiny_data)
        assert (signals == Signal.HOLD.value).all()
    
    def test_ml_strategy_statistical_properties(self, rf_strategy, sample_data):
        """Test statistical properties of ML strategy signals."""
        # Generate multiple signal sets with different data samples
        signal_sets = []
        
        for i in range(3):
            # Use different portions of data to test consistency
            start_idx = i * 50
            end_idx = start_idx + 200
            if end_idx > len(sample_data):
                break
                
            data_subset = sample_data.iloc[start_idx:end_idx].copy()
            if len(data_subset) >= 150:  # Minimum for training
                signals = rf_strategy.generate_signals(data_subset)
                signal_sets.append(signals)
        
        if len(signal_sets) >= 2:
            # Analyze signal properties
            for signals in signal_sets:
                # Basic properties
                assert len(signals) > 0
                assert signals.notna().all()  # No NaN signals
                
                # Signal distribution
                signal_counts = signals.value_counts()
                total_signals = len(signals)
                
                # Should not be all one type (unless market is very unusual)
                dominant_signal_ratio = signal_counts.max() / total_signals
                # Allow for high dominance but not 100%
                assert dominant_signal_ratio < 0.99
    
    def test_ml_strategy_prediction_methods(self, rf_strategy, sample_data):
        """Test ML strategy prediction methods."""
        # Generate signals to train model
        signals = rf_strategy.generate_signals(sample_data)
        
        # Test next day prediction
        prediction = rf_strategy.predict_next_day(sample_data)
        
        assert isinstance(prediction, dict)
        assert 'signal' in prediction
        assert 'confidence' in prediction
        
        if 'probabilities' in prediction and prediction['probabilities']:
            probs = prediction['probabilities']
            assert isinstance(probs, dict)
            assert 'buy' in probs
            assert 'hold' in probs
            assert 'sell' in probs
            
            # Check probabilities are valid
            for prob_value in probs.values():
                assert 0 <= prob_value <= 1
            
            # Should roughly sum to 1
            prob_sum = sum(probs.values())
            assert abs(prob_sum - 1.0) < 0.1  # Allow some tolerance
        
        # Test model statistics
        stats = rf_strategy.get_model_stats()
        assert isinstance(stats, dict)
        assert 'model_type' in stats
        assert stats['model_type'] == 'Random Forest'
        
        # Test feature importance
        importance = rf_strategy.get_feature_importance()
        if importance is not None:
            assert isinstance(importance, pd.DataFrame)
            assert 'feature' in importance.columns
            assert 'importance' in importance.columns
            assert len(importance) > 0