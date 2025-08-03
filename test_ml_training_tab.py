#!/usr/bin/env python3
"""
Unit Tests for ML Training Tab Components

Tests the ML training tab functionality including:
- Cryptocurrency selection
- Algorithm configuration
- Training pipeline
- Model management
- Predictions and backtesting
"""

import unittest
from unittest.mock import Mock, patch, MagicMock, AsyncMock
import pandas as pd
import numpy as np
import asyncio
from datetime import datetime
import sys
import os

# Add the crypto directory to the path
sys.path.insert(0, os.path.abspath('.'))

from crypto_dashboard import MLTrainingTab
from data_loader import CryptoDataLoader


class TestMLTrainingTab(unittest.TestCase):
    """Test cases for MLTrainingTab class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Mock data loader
        self.mock_data_loader = Mock(spec=CryptoDataLoader)
        self.mock_data_loader.get_available_symbols.return_value = [
            'BTCUSDT', 'ETHUSDT', 'ADAUSDT', 'SOLUSDT', 'XRPUSDT'
        ]
        
        # Create sample DataFrame
        self.sample_df = pd.DataFrame({
            'open': np.random.randn(1000) * 100 + 50000,
            'high': np.random.randn(1000) * 100 + 50100,
            'low': np.random.randn(1000) * 100 + 49900,
            'close': np.random.randn(1000) * 100 + 50000,
            'volume': np.random.randn(1000) * 1000 + 10000
        })
        self.sample_df.index = pd.date_range('2023-01-01', periods=1000, freq='D')
        
        self.mock_data_loader.load_symbol_data.return_value = self.sample_df
        
        # Mock UI components
        self.mock_app = Mock()
        
    @patch('crypto_dashboard.ModelManager')
    def test_initialization(self, mock_model_manager):
        """Test ML training tab initialization."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Check initialization
        self.assertEqual(tab.data_loader, self.mock_data_loader)
        self.assertEqual(tab.available_symbols, [])
        self.assertEqual(tab.selected_symbols, [])
        self.assertEqual(tab.training_tasks, {})
        self.assertEqual(tab.trained_models, {})
        
        # Check ML strategies mapping
        self.assertIn('random_forest', tab.ml_strategies)
        self.assertIn('gradient_boosting', tab.ml_strategies)
        self.assertIn('lstm', tab.ml_strategies)
        self.assertIn('dqn', tab.ml_strategies)
        self.assertIn('ensemble', tab.ml_strategies)
        
        # Check default parameters
        self.assertEqual(tab.default_params['train_window'], 500)
        self.assertEqual(tab.default_params['validation_split'], 0.2)
        self.assertEqual(tab.default_params['confidence_threshold'], 0.6)
    
    @patch('crypto_dashboard.ModelManager')
    def test_add_symbol_valid(self, mock_model_manager):
        """Test adding a valid symbol."""
        tab = MLTrainingTab(self.mock_data_loader)
        tab.available_symbols = ['BTCUSDT', 'ETHUSDT']
        
        # Mock UI components
        tab.query_one = Mock()
        mock_display = Mock()
        mock_display.update = Mock()
        tab.query_one.return_value = mock_display
        
        # Test adding symbol
        tab._add_symbol('BTC')
        
        # Should add USDT suffix
        self.assertIn('BTCUSDT', tab.selected_symbols)
        mock_display.update.assert_called()
    
    @patch('crypto_dashboard.ModelManager')
    def test_add_symbol_duplicate(self, mock_model_manager):
        """Test adding duplicate symbol."""
        tab = MLTrainingTab(self.mock_data_loader)
        tab.available_symbols = ['BTCUSDT', 'ETHUSDT']
        tab.selected_symbols = ['BTCUSDT']
        
        # Mock UI components
        tab.query_one = Mock()
        tab._update_status = Mock()
        
        # Test adding duplicate
        tab._add_symbol('BTCUSDT')
        
        # Should not add duplicate
        self.assertEqual(len(tab.selected_symbols), 1)
        tab._update_status.assert_called_with('BTCUSDT already selected')
    
    @patch('crypto_dashboard.ModelManager')
    def test_add_symbol_not_available(self, mock_model_manager):
        """Test adding symbol not in available list."""
        tab = MLTrainingTab(self.mock_data_loader)
        tab.available_symbols = ['BTCUSDT', 'ETHUSDT']
        
        # Mock UI components
        tab.query_one = Mock()
        tab._update_status = Mock()
        
        # Test adding unavailable symbol
        tab._add_symbol('FAKECOIN')
        
        # Should not add
        self.assertEqual(len(tab.selected_symbols), 0)
        tab._update_status.assert_called_with('FAKECOINUSDT not found in available data')
    
    @patch('crypto_dashboard.ModelManager')
    def test_add_symbol_max_limit(self, mock_model_manager):
        """Test adding symbol when at maximum limit."""
        tab = MLTrainingTab(self.mock_data_loader)
        tab.available_symbols = ['BTCUSDT'] * 25  # More than max
        tab.selected_symbols = ['SYMBOL' + str(i) for i in range(20)]  # At max
        
        # Mock UI components
        tab.query_one = Mock()
        tab._update_status = Mock()
        
        # Test adding when at limit
        tab._add_symbol('BTCUSDT')
        
        # Should not add
        self.assertEqual(len(tab.selected_symbols), 20)
        tab._update_status.assert_called_with('Maximum 20 symbols allowed')
    
    @patch('crypto_dashboard.ModelManager')
    def test_toggle_algorithm(self, mock_model_manager):
        """Test algorithm toggling functionality."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Mock UI update
        tab._update_selected_algorithms = Mock()
        
        # Test adding algorithm
        tab._toggle_algorithm('random_forest')
        self.assertIn('random_forest', tab.selected_algorithms)
        
        # Test removing algorithm
        tab._toggle_algorithm('random_forest')
        self.assertNotIn('random_forest', tab.selected_algorithms)
    
    @patch('crypto_dashboard.ModelManager')
    def test_update_selected_symbols_display(self, mock_model_manager):
        """Test selected symbols display update."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Mock UI component
        mock_display = Mock()
        tab.query_one = Mock(return_value=mock_display)
        
        # Test empty selection
        tab._update_selected_symbols()
        mock_display.update.assert_called_with("None selected")
        
        # Test with symbols
        tab.selected_symbols = ['BTCUSDT', 'ETHUSDT']
        tab._update_selected_symbols()
        expected_call = "BTCUSDT | ETHUSDT (2/20)"
        mock_display.update.assert_called_with(expected_call)
    
    @patch('crypto_dashboard.ModelManager')
    def test_update_selected_algorithms_display(self, mock_model_manager):
        """Test selected algorithms display update."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Mock UI component
        mock_display = Mock()
        tab.query_one = Mock(return_value=mock_display)
        
        # Test with algorithms
        tab.selected_algorithms = ['random_forest', 'lstm']
        tab._update_selected_algorithms()
        
        # Should display friendly names
        call_args = mock_display.update.call_args[0][0]
        self.assertIn("Random Forest", call_args)
        self.assertIn("LSTM", call_args)
        self.assertIn("(2 algorithms)", call_args)
    
    @patch('crypto_dashboard.ModelManager')
    def test_update_status(self, mock_model_manager):
        """Test status update functionality."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Mock UI component
        mock_status = Mock()
        tab.query_one = Mock(return_value=mock_status)
        
        # Test status update
        test_message = "Test status message"
        tab._update_status(test_message)
        
        # Should call update with timestamp
        call_args = mock_status.update.call_args[0][0]
        self.assertIn(test_message, call_args)
        self.assertIn("[", call_args)  # Timestamp format
        self.assertIn("]", call_args)
    
    @patch('crypto_dashboard.ModelManager')
    def test_log_training(self, mock_model_manager):
        """Test training log functionality."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Mock UI component
        mock_log = Mock()
        tab.query_one = Mock(return_value=mock_log)
        
        # Test log message
        test_message = "Training started"
        tab._log_training(test_message)
        
        # Should call write_line with timestamp
        call_args = mock_log.write_line.call_args[0][0]
        self.assertIn(test_message, call_args)
        self.assertIn("[", call_args)  # Timestamp format
        self.assertIn("]", call_args)
    
    @patch('crypto_dashboard.ModelManager')
    def test_update_results_table_empty(self, mock_model_manager):
        """Test results table update with no trained models."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Mock UI component
        mock_table = Mock()
        tab.query_one = Mock(return_value=mock_table)
        
        # Test empty results
        tab._update_results_table()
        
        mock_table.clear.assert_called_with(columns=True)
        mock_table.add_columns.assert_called_with("Status")
        mock_table.add_row.assert_called_with("No trained models available")
    
    @patch('crypto_dashboard.ModelManager')
    def test_update_results_table_with_models(self, mock_model_manager):
        """Test results table update with trained models."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Mock UI component
        mock_table = Mock()
        tab.query_one = Mock(return_value=mock_table)
        
        # Create mock trained model
        mock_signals = pd.Series([1, -1, 0, 1, -1])
        tab.trained_models = {
            'BTCUSDT_random_forest': {
                'symbol': 'BTCUSDT',
                'algorithm': 'random_forest',
                'stats': {
                    'latest_training': {
                        'accuracy': 0.75,
                        'f1_score': 0.68
                    }
                },
                'signals': mock_signals,
                'trained_at': datetime(2023, 1, 1, 12, 0, 0)
            }
        }
        
        # Test with models
        tab._update_results_table()
        
        mock_table.clear.assert_called_with(columns=True)
        mock_table.add_columns.assert_called_with("Symbol", "Algorithm", "Accuracy", "F1-Score", "Signals", "Trained At")
        
        # Check if add_row was called with correct data
        args = mock_table.add_row.call_args[0]
        self.assertEqual(args[0], 'BTCUSDT')
        self.assertEqual(args[1], 'Random Forest')
        self.assertEqual(args[2], '0.750')
        self.assertEqual(args[3], '0.680')
        self.assertIn('B:2', args[4])  # 2 buy signals
        self.assertIn('S:2', args[5])  # 2 sell signals


class TestMLTrainingTabAsyncMethods(unittest.IsolatedAsyncioTestCase):
    """Test async methods of MLTrainingTab."""
    
    async def asyncSetUp(self):
        """Set up async test fixtures."""
        self.mock_data_loader = Mock(spec=CryptoDataLoader)
        self.mock_data_loader.get_available_symbols.return_value = [
            'BTCUSDT', 'ETHUSDT', 'ADAUSDT'
        ]
        
        # Create sample DataFrame
        self.sample_df = pd.DataFrame({
            'open': np.random.randn(1000) * 100 + 50000,
            'high': np.random.randn(1000) * 100 + 50100,
            'low': np.random.randn(1000) * 100 + 49900,
            'close': np.random.randn(1000) * 100 + 50000,
            'volume': np.random.randn(1000) * 1000 + 10000
        })
        self.sample_df.index = pd.date_range('2023-01-01', periods=1000, freq='D')
        
        self.mock_data_loader.load_symbol_data.return_value = self.sample_df
    
    @patch('crypto_dashboard.ModelManager')
    @patch('crypto_dashboard.RandomForestStrategy')
    async def test_start_training_pipeline_success(self, mock_rf_strategy, mock_model_manager):
        """Test successful training pipeline execution."""
        tab = MLTrainingTab(self.mock_data_loader)
        tab.selected_symbols = ['BTCUSDT']
        tab.selected_algorithms = ['random_forest']
        
        # Mock UI components
        mock_input = Mock()
        mock_input.value = "500"
        mock_progress = Mock()
        mock_strategy_instance = Mock()
        mock_strategy_instance.generate_signals.return_value = pd.Series([1, 0, -1])
        mock_strategy_instance.get_model_stats.return_value = {
            'latest_training': {'accuracy': 0.8, 'f1_score': 0.75}
        }
        mock_rf_strategy.return_value = mock_strategy_instance
        
        tab.query_one = Mock(side_effect=lambda selector, widget_type=None: {
            "#ml-train-window": mock_input,
            "#ml-val-split": mock_input,
            "#ml-confidence": mock_input,
            "#ml-hyperparameter-toggle": Mock(label="OFF"),
            "#ml-overall-progress": mock_progress,
            "#ml-current-progress": mock_progress
        }.get(selector, Mock()))
        
        tab._update_status = Mock()
        tab._log_training = Mock()
        tab._update_results_table = Mock()
        
        # Execute training pipeline
        await tab._start_training_pipeline()
        
        # Verify training was attempted
        self.assertEqual(len(tab.trained_models), 1)
        tab._update_status.assert_called()
        tab._log_training.assert_called()
    
    @patch('crypto_dashboard.ModelManager')
    async def test_generate_predictions_no_models(self, mock_model_manager):
        """Test prediction generation with no trained models."""
        tab = MLTrainingTab(self.mock_data_loader)
        tab._update_status = Mock()
        
        # Test with no models
        await tab._generate_predictions()
        
        tab._update_status.assert_called_with("No trained models available for predictions")
    
    @patch('crypto_dashboard.ModelManager')
    async def test_generate_predictions_success(self, mock_model_manager):
        """Test successful prediction generation."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Mock trained model with strategy
        mock_strategy = Mock()
        mock_strategy.predict_next_day.return_value = {
            'signal': 'BUY',
            'confidence': 0.85,
            'probabilities': {'buy': 0.85, 'hold': 0.10, 'sell': 0.05}
        }
        
        tab.trained_models = {
            'BTCUSDT_random_forest': {
                'strategy': mock_strategy,
                'symbol': 'BTCUSDT',
                'algorithm': 'random_forest'
            }
        }
        
        # Mock UI components
        mock_display = Mock()
        tab.query_one = Mock(return_value=mock_display)
        tab._update_status = Mock()
        
        # Execute prediction
        await tab._generate_predictions()
        
        # Verify predictions were generated
        mock_display.update.assert_called()
        call_args = mock_display.update.call_args[0][0]
        self.assertIn("BTCUSDT", call_args)
        self.assertIn("BUY", call_args)
        self.assertIn("0.85", call_args)
    
    @patch('crypto_dashboard.ModelManager')
    async def test_run_backtesting_no_models(self, mock_model_manager):
        """Test backtesting with no trained models."""
        tab = MLTrainingTab(self.mock_data_loader)
        tab._update_status = Mock()
        
        # Test with no models
        await tab._run_backtesting()
        
        tab._update_status.assert_called_with("No trained models available for backtesting")
    
    @patch('crypto_dashboard.ModelManager')
    async def test_run_backtesting_success(self, mock_model_manager):
        """Test successful backtesting execution."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Create mock signals
        mock_signals = pd.Series([1, 0, -1, 1, 0], index=self.sample_df.index[:5])
        
        tab.trained_models = {
            'BTCUSDT_random_forest': {
                'strategy': Mock(),
                'symbol': 'BTCUSDT',
                'algorithm': 'random_forest',
                'signals': mock_signals
            }
        }
        
        # Mock UI components
        mock_display = Mock()
        tab.query_one = Mock(return_value=mock_display)
        tab._update_status = Mock()
        
        # Execute backtesting
        await tab._run_backtesting()
        
        # Verify backtesting was performed
        mock_display.update.assert_called()
        call_args = mock_display.update.call_args[0][0]
        self.assertIn("BTCUSDT", call_args)
        self.assertIn("Total Return:", call_args)
        self.assertIn("Sharpe Ratio:", call_args)


class TestMLTrainingTabIntegration(unittest.TestCase):
    """Integration tests for ML training tab components."""
    
    def setUp(self):
        """Set up integration test fixtures."""
        self.mock_data_loader = Mock(spec=CryptoDataLoader)
        self.mock_data_loader.get_available_symbols.return_value = [
            'BTCUSDT', 'ETHUSDT', 'ADAUSDT', 'SOLUSDT', 'XRPUSDT'
        ]
    
    @patch('crypto_dashboard.ModelManager')
    def test_quick_top10_selection(self, mock_model_manager):
        """Test quick selection of top 10 cryptocurrencies."""
        tab = MLTrainingTab(self.mock_data_loader)
        tab.available_symbols = [
            'BTCUSDT', 'ETHUSDT', 'USDCUSDT', 'SOLUSDT', 'XRPUSDT',
            'DOGEUSDT', 'ADAUSDT', 'AVAXUSDT', 'LINKUSDT', 'DOTUSDT'
        ]
        
        # Mock UI updates
        tab._update_selected_symbols = Mock()
        tab._update_status = Mock()
        
        # Simulate quick top10 selection
        tab.on_quick_top10(Mock())
        
        # Should select available symbols
        self.assertEqual(len(tab.selected_symbols), 10)
        self.assertIn('BTCUSDT', tab.selected_symbols)
        self.assertIn('ETHUSDT', tab.selected_symbols)
        tab._update_selected_symbols.assert_called()
    
    @patch('crypto_dashboard.ModelManager')
    def test_algorithm_selection_workflow(self, mock_model_manager):
        """Test complete algorithm selection workflow."""
        tab = MLTrainingTab(self.mock_data_loader)
        tab._update_selected_algorithms = Mock()
        
        # Test individual algorithm selection
        tab.on_select_rf(Mock())
        self.assertIn('random_forest', tab.selected_algorithms)
        
        tab.on_select_lstm(Mock())
        self.assertIn('lstm', tab.selected_algorithms)
        
        # Test select all
        tab.on_select_all(Mock())
        self.assertEqual(len(tab.selected_algorithms), 5)  # All 5 algorithms
        
        # Verify UI updates were called
        self.assertGreater(tab._update_selected_algorithms.call_count, 0)
    
    @patch('crypto_dashboard.ModelManager')
    def test_hyperparameter_toggle(self, mock_model_manager):
        """Test hyperparameter tuning toggle functionality."""
        tab = MLTrainingTab(self.mock_data_loader)
        
        # Mock button
        mock_button = Mock()
        mock_button.label = "OFF"
        tab.query_one = Mock(return_value=mock_button)
        
        # Test toggle on
        tab.on_hyperparameter_toggle(Mock())
        self.assertEqual(mock_button.label, "ON")
        self.assertEqual(mock_button.variant, "success")
        
        # Test toggle off
        mock_button.label = "ON"
        tab.on_hyperparameter_toggle(Mock())
        self.assertEqual(mock_button.label, "OFF")
        self.assertEqual(mock_button.variant, "default")


def run_tests():
    """Run all ML training tab tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestMLTrainingTab,
        TestMLTrainingTabAsyncMethods,
        TestMLTrainingTabIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    print("Running ML Training Tab Tests...")
    print("=" * 50)
    
    success = run_tests()
    
    if success:
        print("\n✅ All tests passed!")
        exit(0)
    else:
        print("\n❌ Some tests failed!")
        exit(1)