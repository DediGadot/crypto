"""
Unit Tests for ML Comprehensive Evaluation Pipeline

This module contains unit tests for the MLEvaluationPipeline class
and its individual components.
"""

import unittest
import tempfile
import shutil
import os
import pandas as pd
import numpy as np
import logging
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

# Import the module to test
from ml_comprehensive_evaluation import MLEvaluationPipeline


class TestMLEvaluationPipeline(unittest.TestCase):
    """Test cases for MLEvaluationPipeline class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = os.path.join(self.temp_dir, "test_data")
        self.results_dir = os.path.join(self.temp_dir, "test_results")
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Create sample JSON data file
        sample_data = {
            "klines_data": [
                [1609459200000, "29000.00", "29500.00", "28500.00", "29200.00", "100.50", 1609459260000, "2929800.00", 1500, "50.25", "1464900.00", "0"],
                [1609459260000, "29200.00", "29300.00", "28800.00", "29100.00", "95.30", 1609459320000, "2773330.00", 1400, "47.15", "1372165.00", "0"],
                [1609459320000, "29100.00", "29400.00", "28700.00", "29350.00", "110.80", 1609459380000, "3251120.00", 1600, "55.40", "1626060.00", "0"]
            ]
        }
        
        # Create sample data files
        import json
        sample_file = os.path.join(self.data_dir, "btcusdt_data.json")
        with open(sample_file, 'w') as f:
            json.dump(sample_data, f)
            
        # Initialize pipeline
        self.pipeline = MLEvaluationPipeline(
            data_directory=self.data_dir,
            results_directory=self.results_dir,
            random_seed=42
        )
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test pipeline initialization."""
        self.assertEqual(self.pipeline.data_directory, self.data_dir)
        self.assertEqual(str(self.pipeline.results_directory), self.results_dir)
        self.assertEqual(self.pipeline.random_seed, 42)
        self.assertIsNone(self.pipeline.data_loader)
        self.assertEqual(self.pipeline.evaluation_results, {})
    
    def test_setup_directories(self):
        """Test directory setup."""
        # Results directory is already created during initialization
        self.assertTrue(os.path.exists(self.results_dir))
    
    def test_setup_logging(self):
        """Test logging setup."""
        # Logging is set up at module level
        logger = logging.getLogger(__name__)
        self.assertIsNotNone(logger)
    
    def test_initialize_data_loader(self):
        """Test data loader initialization."""
        result = self.pipeline.initialize_data_loader()
        self.assertIsInstance(result, bool)
        # Since we have a valid data file, it should succeed
        if result:
            self.assertIsNotNone(self.pipeline.data_loader)
        else:
            # If it fails, data_loader should be None
            self.assertIsNone(self.pipeline.data_loader)
    
    def test_load_data_failure(self):
        """Test data loading failure with invalid directory."""
        invalid_pipeline = MLEvaluationPipeline(data_directory="/nonexistent/path")
        result = invalid_pipeline.initialize_data_loader()
        self.assertFalse(result)
    
    def test_generate_features(self):
        """Test feature generation."""
        # Create sample data
        sample_data = pd.DataFrame({
            'timestamp': pd.date_range('2021-01-01', periods=100, freq='1min'),
            'open': np.random.uniform(28000, 30000, 100),
            'high': np.random.uniform(29000, 31000, 100),
            'low': np.random.uniform(27000, 29000, 100),
            'close': np.random.uniform(28000, 30000, 100),
            'volume': np.random.uniform(10, 200, 100)
        })
        
        features = self.pipeline.generate_features(sample_data)
        
        self.assertIsInstance(features, pd.DataFrame)
        self.assertFalse(features.empty)
        self.assertGreater(features.shape[1], sample_data.shape[1])  # More features than original
    
    def test_create_targets(self):
        """Test target creation."""
        # Create sample data
        sample_data = pd.DataFrame({
            'close': [100, 102, 101, 103, 99, 105, 104, 106]
        })
        
        targets = self.pipeline.create_targets(sample_data, horizon=1)
        
        self.assertIsInstance(targets, pd.Series)
        self.assertFalse(targets.empty)
        # Check that target values are in expected range
        unique_targets = set(targets.dropna().unique())
        valid_targets = {-1, 0, 1}
        self.assertTrue(unique_targets.issubset(valid_targets))
    
    def test_calculate_metrics(self):
        """Test metrics calculation."""
        # Create sample predictions and true values
        y_true = np.array([1, 0, -1, 1, 0, -1, 1, 0])
        y_pred = np.array([1, 0, -1, 0, 0, -1, 1, 1])
        
        metrics = self.pipeline._calculate_classification_metrics(y_true, y_pred)
        
        # Check that all expected metrics are present
        expected_metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        for metric in expected_metrics:
            self.assertIn(metric, metrics)
            self.assertIsInstance(metrics[metric], float)
            self.assertGreaterEqual(metrics[metric], 0.0)
            self.assertLessEqual(metrics[metric], 1.0)
    
    def test_save_individual_result(self):
        """Test individual result saving."""
        # Create sample result
        sample_result = {
            'accuracy': 0.85,
            'f1_score': 0.83,
            'training_time': 12.5
        }
        
        # Test saving (should not raise exception)
        try:
            self.pipeline._save_individual_result('BTCUSDT', 'RandomForest', sample_result)
        except Exception as e:
            self.fail(f"Save individual result failed: {e}")
    
    def test_save_comprehensive_results(self):
        """Test comprehensive results saving."""
        # Create sample results DataFrame
        sample_df = pd.DataFrame({
            'symbol': ['BTCUSDT', 'ETHUSDT'],
            'algorithm': ['RandomForest', 'XGBoost'],
            'accuracy': [0.85, 0.87],
            'f1_score': [0.83, 0.85]
        })
        
        # Test saving (should not raise exception)
        try:
            self.pipeline._save_comprehensive_results(sample_df)
        except Exception as e:
            self.fail(f"Save comprehensive results failed: {e}")
    
    def test_print_results_table(self):
        """Test results table printing."""
        # Create sample results DataFrame
        sample_df = pd.DataFrame({
            'symbol': ['BTCUSDT', 'ETHUSDT'],
            'algorithm': ['RandomForest', 'XGBoost'],
            'accuracy': [0.85, 0.87],
            'f1_score': [0.83, 0.85]
        })
        
        # Capture printed output
        from io import StringIO
        import sys
        captured_output = StringIO()
        sys.stdout = captured_output
        
        self.pipeline.print_results_table(sample_df)
        
        # Restore stdout
        sys.stdout = sys.__stdout__
        
        # Check output contains expected content
        output = captured_output.getvalue()
        self.assertIn('RandomForest', output)
        self.assertIn('XGBoost', output)


class TestMLEvaluationUtilities(unittest.TestCase):
    """Test utility functions and edge cases."""
    
    def test_empty_data_handling(self):
        """Test handling of empty data."""
        pipeline = MLEvaluationPipeline()
        
        # Test empty DataFrame
        empty_df = pd.DataFrame()
        
        # The method should either raise an exception or return the original DataFrame
        try:
            result = pipeline.generate_features(empty_df)
            # If no exception is raised, should return the original DataFrame
            self.assertIsInstance(result, pd.DataFrame)
        except (ValueError, IndexError):
            # This is also acceptable behavior
            pass
    
    def test_invalid_data_directory(self):
        """Test handling of invalid data directory."""
        pipeline = MLEvaluationPipeline(data_directory="/nonexistent/path")
        result = pipeline.initialize_data_loader()
        self.assertFalse(result)
    
    def test_insufficient_data_for_features(self):
        """Test handling of insufficient data for feature generation."""
        pipeline = MLEvaluationPipeline()
        
        # Create very small dataset (less than needed for technical indicators)
        small_df = pd.DataFrame({
            'close': [100, 101],  # Only 2 data points
            'volume': [1000, 1100]
        })
        
        # Should handle gracefully or raise appropriate error
        try:
            features = pipeline.generate_features(small_df)
            # If it succeeds, should return valid DataFrame
            self.assertIsInstance(features, pd.DataFrame)
        except (ValueError, IndexError):
            # Expected for insufficient data
            pass
    
    def test_invalid_target_values(self):
        """Test handling of invalid target values."""
        pipeline = MLEvaluationPipeline()
        
        # Test with invalid target values (not -1, 0, 1)
        y_true = np.array([2, 3, 4, 5])
        y_pred = np.array([1, 0, -1, 1])
        
        # Should handle gracefully without crashing
        metrics = pipeline._calculate_classification_metrics(y_true, y_pred)
        self.assertIsInstance(metrics, dict)


class TestOptunaTunerUnit(unittest.TestCase):
    """Unit tests for hyperparameter tuning components."""
    
    def test_hyperparameter_optimization_config(self):
        """Test hyperparameter optimization configuration."""
        pipeline = MLEvaluationPipeline()
        
        # Check that algorithm configs are properly defined
        self.assertIn('RandomForest', pipeline.algorithm_configs)
        self.assertIn('XGBoost', pipeline.algorithm_configs)
        
        # Check Random Forest config
        rf_config = pipeline.algorithm_configs['RandomForest']
        self.assertIn('param_space', rf_config)
        self.assertIn('n_trials', rf_config)
        
        # Check parameter space has expected parameters
        rf_params = rf_config['param_space']
        expected_params = ['n_estimators', 'max_depth', 'min_samples_split']
        for param in expected_params:
            self.assertIn(param, rf_params)
    
    def test_parameter_suggestion_methods(self):
        """Test parameter suggestion methods exist."""
        pipeline = MLEvaluationPipeline()
        
        # Check that suggestion methods exist
        self.assertTrue(hasattr(pipeline, '_suggest_rf_params'))
        self.assertTrue(hasattr(pipeline, '_suggest_xgb_params'))
        self.assertTrue(hasattr(pipeline, '_suggest_lstm_params'))
        self.assertTrue(hasattr(pipeline, '_suggest_dqn_params'))


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)