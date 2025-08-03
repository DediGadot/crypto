#!/usr/bin/env python3
"""
Integration Tests for ML Training Pipeline Workflow

Tests the complete end-to-end ML training pipeline including:
- Data loading and preprocessing
- Model training across multiple algorithms
- Model persistence and loading
- Prediction generation
- Backtesting integration
- Error handling and edge cases
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import pandas as pd
import numpy as np
import tempfile
import shutil
import os
import sys
from pathlib import Path
import asyncio
from datetime import datetime, timedelta

# Add the crypto directory to the path
sys.path.insert(0, os.path.abspath('.'))

from crypto_dashboard import MLTrainingTab
from data_loader import CryptoDataLoader
from crypto_algo_trading.ml_models import ModelManager


class TestMLPipelineIntegration(unittest.IsolatedAsyncioTestCase):
    """Integration tests for the complete ML training pipeline."""
    
    async def asyncSetUp(self):
        """Set up integration test fixtures."""
        # Create temporary directory for models
        self.temp_dir = tempfile.mkdtemp()
        
        # Create mock data loader with realistic data
        self.mock_data_loader = Mock(spec=CryptoDataLoader)
        self.mock_data_loader.get_available_symbols.return_value = [
            'BTCUSDT', 'ETHUSDT', 'ADAUSDT', 'SOLUSDT'
        ]
        
        # Create realistic cryptocurrency data
        np.random.seed(42)  # For reproducible tests
        dates = pd.date_range('2022-01-01', '2023-12-31', freq='D')
        n_days = len(dates)
        
        # Generate realistic price data with trends and volatility
        base_price = 50000
        price_changes = np.random.normal(0.001, 0.03, n_days)  # Daily returns
        prices = [base_price]
        
        for change in price_changes[:-1]:
            new_price = prices[-1] * (1 + change)
            prices.append(max(new_price, 1))  # Prevent negative prices
        
        # Create OHLCV data
        closes = np.array(prices)
        opens = closes * (1 + np.random.normal(0, 0.005, n_days))
        highs = np.maximum(opens, closes) * (1 + np.abs(np.random.normal(0, 0.01, n_days)))
        lows = np.minimum(opens, closes) * (1 - np.abs(np.random.normal(0, 0.01, n_days)))
        volumes = np.random.lognormal(10, 0.5, n_days)
        
        self.realistic_df = pd.DataFrame({
            'open': opens,
            'high': highs,
            'low': lows,
            'close': closes,
            'volume': volumes
        }, index=dates)
        
        self.mock_data_loader.load_symbol_data.return_value = self.realistic_df
        
        # Create ML training tab with temporary model directory
        with patch('crypto_dashboard.ModelManager') as mock_model_manager_class:
            mock_model_manager = Mock()
            mock_model_manager.list_models.return_value = []
            mock_model_manager_class.return_value = mock_model_manager
            
            self.ml_tab = MLTrainingTab(self.mock_data_loader)
            self.ml_tab.model_manager = mock_model_manager
    
    async def asyncTearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    async def test_complete_training_pipeline(self):
        """Test the complete training pipeline from start to finish."""
        # Setup
        self.ml_tab.selected_symbols = ['BTCUSDT']
        self.ml_tab.selected_algorithms = ['random_forest']
        
        # Mock UI components
        mock_ui_components = {
            "#ml-train-window": Mock(value="100"),
            "#ml-val-split": Mock(value="0.2"),
            "#ml-confidence": Mock(value="0.6"),
            "#ml-hyperparameter-toggle": Mock(label="OFF"),
            "#ml-overall-progress": Mock(),
            "#ml-current-progress": Mock(),
            "#ml-training-status": Mock(),
            "#ml-training-log": Mock(),
            "#ml-results-table": Mock()
        }
        
        def mock_query_one(selector, widget_type=None):
            return mock_ui_components.get(selector, Mock())
        
        self.ml_tab.query_one = mock_query_one
        
        # Mock strategy creation and training
        with patch('crypto_dashboard.RandomForestStrategy') as mock_rf_class:
            mock_strategy = Mock()
            mock_strategy.generate_signals.return_value = pd.Series([1, 0, -1, 1, 0] * 100)
            mock_strategy.get_model_stats.return_value = {
                'latest_training': {
                    'accuracy': 0.75,
                    'f1_score': 0.68,
                    'samples': 400
                },
                'model_type': 'Random Forest'
            }
            mock_rf_class.return_value = mock_strategy
            
            # Execute training pipeline
            await self.ml_tab._start_training_pipeline()
            
            # Verify training completed
            self.assertEqual(len(self.ml_tab.trained_models), 1)
            
            # Verify model was created with correct parameters
            mock_rf_class.assert_called_once()
            call_kwargs = mock_rf_class.call_args.kwargs
            self.assertEqual(call_kwargs['train_window'], 100)
            self.assertEqual(call_kwargs['confidence_threshold'], 0.6)
            self.assertFalse(call_kwargs['use_hyperparameter_tuning'])
            
            # Verify model was trained
            mock_strategy.generate_signals.assert_called_once()
            mock_strategy.get_model_stats.assert_called_once()
    
    async def test_multi_symbol_multi_algorithm_training(self):
        """Test training multiple algorithms on multiple symbols."""
        # Setup multiple symbols and algorithms
        self.ml_tab.selected_symbols = ['BTCUSDT', 'ETHUSDT']
        self.ml_tab.selected_algorithms = ['random_forest', 'lstm']
        
        # Mock UI components
        mock_ui_components = {
            "#ml-train-window": Mock(value="200"),
            "#ml-val-split": Mock(value="0.3"),
            "#ml-confidence": Mock(value="0.7"),
            "#ml-hyperparameter-toggle": Mock(label="ON"),
            "#ml-overall-progress": Mock(),
            "#ml-current-progress": Mock()
        }
        
        self.ml_tab.query_one = Mock(side_effect=lambda s, wt=None: mock_ui_components.get(s, Mock()))
        
        # Mock both strategy classes
        with patch('crypto_dashboard.RandomForestStrategy') as mock_rf, \
             patch('crypto_dashboard.LSTMStrategy') as mock_lstm:
            
            # Setup mock strategies
            for mock_strategy_class in [mock_rf, mock_lstm]:
                mock_strategy = Mock()
                mock_strategy.generate_signals.return_value = pd.Series([1, -1, 0] * 200)
                mock_strategy.get_model_stats.return_value = {
                    'latest_training': {'accuracy': 0.80, 'f1_score': 0.75}
                }
                mock_strategy_class.return_value = mock_strategy
            
            # Execute training
            await self.ml_tab._start_training_pipeline()
            
            # Verify all combinations were trained
            expected_models = 2 * 2  # 2 symbols × 2 algorithms
            self.assertEqual(len(self.ml_tab.trained_models), expected_models)
            
            # Verify both strategy types were called
            self.assertEqual(mock_rf.call_count, 2)  # Once per symbol
            self.assertEqual(mock_lstm.call_count, 2)  # Once per symbol
    
    async def test_training_with_insufficient_data(self):
        """Test training behavior with insufficient data."""
        # Create small dataset
        small_df = self.realistic_df.iloc[:50]  # Only 50 days
        self.mock_data_loader.load_symbol_data.return_value = small_df
        
        self.ml_tab.selected_symbols = ['BTCUSDT']
        self.ml_tab.selected_algorithms = ['random_forest']
        
        # Mock UI components
        mock_ui_components = {
            "#ml-train-window": Mock(value="100"),  # Requires 100 days but only have 50
            "#ml-val-split": Mock(value="0.2"),
            "#ml-confidence": Mock(value="0.6"),
            "#ml-hyperparameter-toggle": Mock(label="OFF"),
            "#ml-overall-progress": Mock(),
            "#ml-current-progress": Mock()
        }
        
        self.ml_tab.query_one = Mock(side_effect=lambda s, wt=None: mock_ui_components.get(s, Mock()))
        self.ml_tab._log_training = Mock()
        
        # Execute training
        await self.ml_tab._start_training_pipeline()
        
        # Verify no models were trained due to insufficient data
        self.assertEqual(len(self.ml_tab.trained_models), 0)
        
        # Verify appropriate log message was recorded
        log_calls = [call[0][0] for call in self.ml_tab._log_training.call_args_list]
        insufficient_data_logged = any("Insufficient data" in call for call in log_calls)
        self.assertTrue(insufficient_data_logged)
    
    async def test_prediction_generation_workflow(self):
        """Test the complete prediction generation workflow."""
        # Setup trained model
        mock_strategy = Mock()
        mock_strategy.predict_next_day.return_value = {
            'signal': 'BUY',
            'confidence': 0.85,
            'probabilities': {
                'buy': 0.85,
                'hold': 0.10,
                'sell': 0.05
            },
            'timestamp': datetime.now()
        }
        
        self.ml_tab.trained_models = {
            'BTCUSDT_random_forest': {
                'strategy': mock_strategy,
                'symbol': 'BTCUSDT',
                'algorithm': 'random_forest'
            }
        }
        
        # Mock UI components
        mock_display = Mock()
        self.ml_tab.query_one = Mock(return_value=mock_display)
        self.ml_tab._update_status = Mock()
        
        # Execute prediction generation
        await self.ml_tab._generate_predictions()
        
        # Verify prediction was generated
        mock_strategy.predict_next_day.assert_called_once_with(self.realistic_df)
        
        # Verify UI was updated with predictions
        mock_display.update.assert_called_once()
        prediction_text = mock_display.update.call_args[0][0]
        
        self.assertIn("BTCUSDT", prediction_text)
        self.assertIn("BUY", prediction_text)
        self.assertIn("0.85", prediction_text)
        self.assertIn("Probabilities", prediction_text)
    
    async def test_backtesting_workflow(self):
        """Test the complete backtesting workflow."""
        # Create realistic signals aligned with price data
        n_signals = len(self.realistic_df)
        # Generate some buy/sell signals
        signals = pd.Series(
            np.random.choice([-1, 0, 1], size=n_signals, p=[0.2, 0.6, 0.2]),
            index=self.realistic_df.index
        )
        
        self.ml_tab.trained_models = {
            'BTCUSDT_random_forest': {
                'strategy': Mock(),
                'symbol': 'BTCUSDT',
                'algorithm': 'random_forest',
                'signals': signals
            }
        }
        
        # Mock UI components
        mock_display = Mock()
        self.ml_tab.query_one = Mock(return_value=mock_display)
        self.ml_tab._update_status = Mock()
        
        # Execute backtesting
        await self.ml_tab._run_backtesting()
        
        # Verify backtesting results were generated
        mock_display.update.assert_called_once()
        backtest_text = mock_display.update.call_args[0][0]
        
        self.assertIn("BTCUSDT", backtest_text)
        self.assertIn("Total Return:", backtest_text)
        self.assertIn("Sharpe Ratio:", backtest_text)
        self.assertIn("Max Drawdown:", backtest_text)
        self.assertIn("Win Rate:", backtest_text)
    
    async def test_error_handling_in_training(self):
        """Test error handling during training pipeline."""
        self.ml_tab.selected_symbols = ['BTCUSDT']
        self.ml_tab.selected_algorithms = ['random_forest']
        
        # Mock UI components
        mock_ui_components = {
            "#ml-train-window": Mock(value="500"),
            "#ml-val-split": Mock(value="0.2"),
            "#ml-confidence": Mock(value="0.6"),
            "#ml-hyperparameter-toggle": Mock(label="OFF"),
            "#ml-overall-progress": Mock(),
            "#ml-current-progress": Mock()
        }
        
        self.ml_tab.query_one = Mock(side_effect=lambda s, wt=None: mock_ui_components.get(s, Mock()))
        self.ml_tab._log_training = Mock()
        self.ml_tab._update_status = Mock()
        
        # Mock strategy to raise exception
        with patch('crypto_dashboard.RandomForestStrategy') as mock_rf:
            mock_rf.side_effect = Exception("Training failed")
            
            # Execute training
            await self.ml_tab._start_training_pipeline()
            
            # Verify error was handled
            log_calls = [call[0][0] for call in self.ml_tab._log_training.call_args_list]
            error_logged = any("Error training" in call and "Training failed" in call for call in log_calls)
            self.assertTrue(error_logged)
            
            # Verify no models were created
            self.assertEqual(len(self.ml_tab.trained_models), 0)
    
    async def test_model_persistence_integration(self):
        """Test integration with model persistence system."""
        # Setup mock model manager to track save/load operations
        saved_models = []
        
        def mock_save_model(model, model_name, model_type, performance_metrics, **kwargs):
            model_id = f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            saved_models.append({
                'model_id': model_id,
                'model_name': model_name,
                'model_type': model_type,
                'performance_metrics': performance_metrics
            })
            return model_id
        
        def mock_list_models():
            return saved_models
        
        self.ml_tab.model_manager.save_model = mock_save_model
        self.ml_tab.model_manager.list_models = mock_list_models
        
        # Setup training
        self.ml_tab.selected_symbols = ['BTCUSDT']
        self.ml_tab.selected_algorithms = ['random_forest']
        
        mock_ui_components = {
            "#ml-train-window": Mock(value="100"),
            "#ml-val-split": Mock(value="0.2"),
            "#ml-confidence": Mock(value="0.6"),
            "#ml-hyperparameter-toggle": Mock(label="OFF"),
            "#ml-overall-progress": Mock(),
            "#ml-current-progress": Mock(),
            "#ml-models-table": Mock()
        }
        
        self.ml_tab.query_one = Mock(side_effect=lambda s, wt=None: mock_ui_components.get(s, Mock()))
        
        # Mock successful training
        with patch('crypto_dashboard.RandomForestStrategy') as mock_rf:
            mock_strategy = Mock()
            mock_strategy.generate_signals.return_value = pd.Series([1, 0, -1] * 50)
            mock_strategy.get_model_stats.return_value = {
                'latest_training': {'accuracy': 0.75, 'f1_score': 0.68}
            }
            mock_rf.return_value = mock_strategy
            
            # Execute training
            await self.ml_tab._start_training_pipeline()
            
            # Verify model was saved
            self.assertEqual(len(saved_models), 1)
            saved_model = saved_models[0]
            self.assertEqual(saved_model['model_type'], 'random_forest')
            self.assertIn('accuracy', saved_model['performance_metrics'])
    
    async def test_hyperparameter_tuning_integration(self):
        """Test integration with hyperparameter tuning."""
        self.ml_tab.selected_symbols = ['BTCUSDT']
        self.ml_tab.selected_algorithms = ['random_forest']
        
        # Mock UI components with hyperparameter tuning enabled
        mock_ui_components = {
            "#ml-train-window": Mock(value="200"),
            "#ml-val-split": Mock(value="0.2"),
            "#ml-confidence": Mock(value="0.6"),
            "#ml-hyperparameter-toggle": Mock(label="ON"),  # Enable hyperparameter tuning
            "#ml-overall-progress": Mock(),
            "#ml-current-progress": Mock()
        }
        
        self.ml_tab.query_one = Mock(side_effect=lambda s, wt=None: mock_ui_components.get(s, Mock()))
        
        # Mock strategy with hyperparameter tuning
        with patch('crypto_dashboard.RandomForestStrategy') as mock_rf:
            mock_strategy = Mock()
            mock_strategy.generate_signals.return_value = pd.Series([1, 0, -1] * 100)
            mock_strategy.get_model_stats.return_value = {
                'latest_training': {'accuracy': 0.82, 'f1_score': 0.78}  # Better performance with tuning
            }
            mock_rf.return_value = mock_strategy
            
            # Execute training
            await self.ml_tab._start_training_pipeline()
            
            # Verify strategy was created with hyperparameter tuning enabled
            mock_rf.assert_called_once()
            call_kwargs = mock_rf.call_args.kwargs
            self.assertTrue(call_kwargs['use_hyperparameter_tuning'])


class TestMLPipelineErrorScenarios(unittest.IsolatedAsyncioTestCase):
    """Test error scenarios and edge cases in ML pipeline."""
    
    async def asyncSetUp(self):
        """Set up error scenario test fixtures."""
        self.mock_data_loader = Mock(spec=CryptoDataLoader)
        self.mock_data_loader.get_available_symbols.return_value = ['BTCUSDT']
        
        with patch('crypto_dashboard.ModelManager'):
            self.ml_tab = MLTrainingTab(self.mock_data_loader)
    
    async def test_data_loading_failure(self):
        """Test handling of data loading failures."""
        # Mock data loader to return None (failure)
        self.mock_data_loader.load_symbol_data.return_value = None
        
        self.ml_tab.selected_symbols = ['BTCUSDT']
        self.ml_tab.selected_algorithms = ['random_forest']
        
        # Mock UI components
        mock_ui_components = {
            "#ml-train-window": Mock(value="500"),
            "#ml-val-split": Mock(value="0.2"),
            "#ml-confidence": Mock(value="0.6"),
            "#ml-hyperparameter-toggle": Mock(label="OFF"),
            "#ml-overall-progress": Mock(),
            "#ml-current-progress": Mock()
        }
        
        self.ml_tab.query_one = Mock(side_effect=lambda s, wt=None: mock_ui_components.get(s, Mock()))
        self.ml_tab._log_training = Mock()
        
        # Execute training
        await self.ml_tab._start_training_pipeline()
        
        # Verify error was logged
        log_calls = [call[0][0] for call in self.ml_tab._log_training.call_args_list]
        data_error_logged = any("Insufficient data" in call for call in log_calls)
        self.assertTrue(data_error_logged)
        
        # Verify no models were trained
        self.assertEqual(len(self.ml_tab.trained_models), 0)
    
    async def test_corrupted_data_handling(self):
        """Test handling of corrupted or invalid data."""
        # Create corrupted DataFrame with NaN values
        corrupted_df = pd.DataFrame({
            'open': [np.nan] * 1000,
            'high': [np.nan] * 1000,
            'low': [np.nan] * 1000,
            'close': [np.nan] * 1000,
            'volume': [np.nan] * 1000
        })
        corrupted_df.index = pd.date_range('2023-01-01', periods=1000, freq='D')
        
        self.mock_data_loader.load_symbol_data.return_value = corrupted_df
        
        self.ml_tab.selected_symbols = ['BTCUSDT']
        self.ml_tab.selected_algorithms = ['random_forest']
        
        # Mock UI components
        mock_ui_components = {
            "#ml-train-window": Mock(value="500"),
            "#ml-val-split": Mock(value="0.2"),
            "#ml-confidence": Mock(value="0.6"),
            "#ml-hyperparameter-toggle": Mock(label="OFF"),
            "#ml-overall-progress": Mock(),
            "#ml-current-progress": Mock()
        }
        
        self.ml_tab.query_one = Mock(side_effect=lambda s, wt=None: mock_ui_components.get(s, Mock()))
        self.ml_tab._log_training = Mock()
        
        # Mock strategy that fails with corrupted data
        with patch('crypto_dashboard.RandomForestStrategy') as mock_rf:
            mock_rf.side_effect = ValueError("Invalid data for training")
            
            # Execute training
            await self.ml_tab._start_training_pipeline()
            
            # Verify error was handled
            log_calls = [call[0][0] for call in self.ml_tab._log_training.call_args_list]
            error_logged = any("Error training" in call for call in log_calls)
            self.assertTrue(error_logged)
    
    async def test_prediction_with_no_trained_models(self):
        """Test prediction generation when no models are trained."""
        # Ensure no trained models
        self.ml_tab.trained_models = {}
        self.ml_tab._update_status = Mock()
        
        # Execute prediction
        await self.ml_tab._generate_predictions()
        
        # Verify appropriate status message
        self.ml_tab._update_status.assert_called_with("No trained models available for predictions")
    
    async def test_backtesting_with_invalid_signals(self):
        """Test backtesting with invalid or empty signals."""
        # Setup model with empty signals
        self.ml_tab.trained_models = {
            'BTCUSDT_random_forest': {
                'strategy': Mock(),
                'symbol': 'BTCUSDT',
                'algorithm': 'random_forest',
                'signals': pd.Series(dtype=float)  # Empty series
            }
        }
        
        # Create minimal valid data
        self.mock_data_loader.load_symbol_data.return_value = pd.DataFrame({
            'close': [100, 101, 99, 102, 98]
        })
        
        # Mock UI components
        mock_display = Mock()
        self.ml_tab.query_one = Mock(return_value=mock_display)
        self.ml_tab._update_status = Mock()
        
        # Execute backtesting
        await self.ml_tab._run_backtesting()
        
        # Verify backtesting completed without error
        # (Should handle empty signals gracefully)
        self.ml_tab._update_status.assert_called_with("Backtesting completed successfully")


def run_integration_tests():
    """Run all ML integration tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestMLPipelineIntegration,
        TestMLPipelineErrorScenarios
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    print("Running ML Pipeline Integration Tests...")
    print("=" * 60)
    
    success = run_integration_tests()
    
    if success:
        print("\n✅ All integration tests passed!")
        exit(0)
    else:
        print("\n❌ Some integration tests failed!")
        exit(1)