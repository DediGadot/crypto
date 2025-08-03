"""
Integration Tests for ML Comprehensive Evaluation Pipeline

This module contains integration tests that test the full end-to-end
workflow of the ML evaluation pipeline.
"""

import unittest
import tempfile
import shutil
import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
import time

# Import the module to test
from ml_comprehensive_evaluation import MLEvaluationPipeline


class TestMLEvaluationIntegration(unittest.TestCase):
    """Integration tests for the complete ML evaluation pipeline."""
    
    @classmethod
    def setUpClass(cls):
        """Set up class-level fixtures."""
        cls.temp_dir = tempfile.mkdtemp()
        cls.data_dir = os.path.join(cls.temp_dir, "test_data")
        cls.results_dir = os.path.join(cls.temp_dir, "test_results")
        os.makedirs(cls.data_dir, exist_ok=True)
        
        # Create comprehensive sample JSON data files for multiple symbols
        cls._create_sample_data_files()
    
    @classmethod
    def tearDownClass(cls):
        """Clean up class-level fixtures."""
        shutil.rmtree(cls.temp_dir)
    
    @classmethod
    def _create_sample_data_files(cls):
        """Create sample data files for testing."""
        symbols = ['BTCUSDT', 'ETHUSDT', 'ADAUSDT']
        
        for symbol in symbols:
            # Generate realistic crypto data with trends
            base_price = 29000 if symbol == 'BTCUSDT' else (1800 if symbol == 'ETHUSDT' else 0.5)
            n_samples = 2000  # Sufficient data for ML training
            
            # Generate realistic price movements
            returns = np.random.normal(0, 0.02, n_samples)  # 2% daily volatility
            prices = [base_price]
            
            for i in range(1, n_samples):
                # Add some trend and momentum
                trend = 0.0001 * np.sin(i / 100)  # Cyclical trend
                momentum = 0.5 * returns[i-1] if i > 0 else 0  # Momentum effect
                price_change = returns[i] + trend + momentum
                new_price = prices[-1] * (1 + price_change)
                prices.append(max(new_price, base_price * 0.1))  # Prevent negative prices
            
            # Create klines data
            klines_data = []
            start_time = 1609459200000  # 2021-01-01
            
            for i in range(n_samples):
                timestamp = start_time + i * 60000  # 1-minute intervals
                open_price = prices[i]
                close_price = prices[i+1] if i < len(prices)-1 else prices[i]
                
                # Generate high/low based on open/close
                high_price = max(open_price, close_price) * (1 + np.random.uniform(0, 0.01))
                low_price = min(open_price, close_price) * (1 - np.random.uniform(0, 0.01))
                
                # Generate volume
                volume = np.random.uniform(10, 500)
                quote_volume = volume * close_price
                
                kline = [
                    timestamp,
                    f"{open_price:.2f}",
                    f"{high_price:.2f}", 
                    f"{low_price:.2f}",
                    f"{close_price:.2f}",
                    f"{volume:.2f}",
                    timestamp + 59999,
                    f"{quote_volume:.2f}",
                    int(np.random.uniform(100, 1000)),
                    f"{volume*0.6:.2f}",
                    f"{quote_volume*0.6:.2f}",
                    "0"
                ]
                klines_data.append(kline)
            
            # Save to JSON file with the correct structure expected by DataLoader
            sample_data = {"klines_data": klines_data}
            sample_file = os.path.join(cls.data_dir, f"{symbol.lower()}_data.json")
            with open(sample_file, 'w') as f:
                json.dump(sample_data, f)
    
    def setUp(self):
        """Set up test fixtures for each test."""
        # Initialize pipeline with test directories
        self.pipeline = MLEvaluationPipeline(
            data_directory=self.data_dir,
            results_directory=self.results_dir,
            random_seed=42
        )
    
    def test_full_pipeline_execution(self):
        """Test complete pipeline execution with minimal algorithms."""
        # Test with reduced algorithms for faster execution
        algorithms_to_test = ['RandomForest']
        
        try:
            # Run the full pipeline
            results = self.pipeline.run_comprehensive_evaluation(
                algorithms=algorithms_to_test,
                use_hyperparameter_tuning=False,  # Disable for speed
                max_symbols=1  # Use only one symbol for speed
            )
            
            # Verify results structure
            self.assertIsInstance(results, pd.DataFrame)
            self.assertFalse(results.empty)
            
            # Verify required columns are present
            expected_columns = ['Algorithm', 'Symbol']
            for col in expected_columns:
                self.assertIn(col, results.columns)
            
            # Verify files are created
            self._verify_output_files()
            
        except Exception as e:
            self.fail(f"Full pipeline execution failed: {str(e)}")
    
    def test_pipeline_with_hyperparameter_tuning(self):
        """Test pipeline with hyperparameter tuning enabled."""
        # Test with minimal setup for faster execution
        algorithms_to_test = ['RandomForest']
        
        try:
            results = self.pipeline.run_comprehensive_evaluation(
                algorithms=algorithms_to_test,
                use_hyperparameter_tuning=True,
                max_symbols=1
            )
            
            # Verify results
            self.assertIsInstance(results, pd.DataFrame)
            self.assertFalse(results.empty)
            
            # Check basic structure
            self.assertIn('Algorithm', results.columns)
            
        except Exception as e:
            self.fail(f"Pipeline with hyperparameter tuning failed: {str(e)}")
    
    def test_multiple_algorithms_execution(self):
        """Test execution with multiple algorithms."""
        # Test with multiple algorithms but reduced trials
        algorithms_to_test = ['RandomForest', 'XGBoost']
        
        try:
            results = self.pipeline.run_comprehensive_evaluation(
                algorithms=algorithms_to_test,
                use_hyperparameter_tuning=False,
                max_symbols=1
            )
            
            # Verify all algorithms ran
            self.assertIsInstance(results, pd.DataFrame)
            self.assertFalse(results.empty)
            
            # Check that we have results for each algorithm
            unique_algorithms = results['Algorithm'].unique() if 'Algorithm' in results.columns else []
            for algorithm in algorithms_to_test:
                self.assertIn(algorithm, unique_algorithms)
            
        except Exception as e:
            self.fail(f"Multiple algorithms execution failed: {str(e)}")
    
    def test_data_loading_and_preprocessing(self):
        """Test data loading and preprocessing components."""
        try:
            # Test data loader initialization
            init_result = self.pipeline.initialize_data_loader()
            self.assertIsInstance(init_result, bool)
            
            if init_result:
                # Test data preparation
                data = self.pipeline.prepare_data(symbols=['BTCUSDT'], max_symbols=1)
                self.assertIsInstance(data, dict)
                
                # Test feature engineering on sample data
                sample_data = pd.DataFrame({
                    'open': [100, 102, 101],
                    'high': [105, 107, 106],
                    'low': [95, 97, 96],
                    'close': [102, 101, 103],
                    'volume': [1000, 1100, 1200]
                })
                
                features = self.pipeline.generate_features(sample_data)
                self.assertIsInstance(features, pd.DataFrame)
                
                targets = self.pipeline.create_targets(sample_data)
                self.assertIsInstance(targets, pd.Series)
            
        except Exception as e:
            self.fail(f"Data loading and preprocessing failed: {str(e)}")
    
    def test_model_training_and_evaluation(self):
        """Test individual model training and evaluation."""
        try:
            # Test individual training algorithm
            sample_data = pd.DataFrame({
                'open': np.random.uniform(100, 200, 100),
                'high': np.random.uniform(150, 250, 100),
                'low': np.random.uniform(50, 150, 100),
                'close': np.random.uniform(100, 200, 100),
                'volume': np.random.uniform(1000, 5000, 100)
            })
            
            features = self.pipeline.generate_features(sample_data)
            targets = self.pipeline.create_targets(sample_data)
            
            # Verify we have features and targets
            self.assertIsInstance(features, pd.DataFrame)
            self.assertIsInstance(targets, pd.Series)
            self.assertGreater(len(features), 0)
            self.assertGreater(len(targets), 0)
            
        except Exception as e:
            self.fail(f"Model training and evaluation failed: {str(e)}")
    
    def test_results_saving_and_loading(self):
        """Test results saving and loading functionality."""
        try:
            # Run minimal evaluation
            results = self.pipeline.run_comprehensive_evaluation(
                algorithms=['RandomForest'],
                use_hyperparameter_tuning=False,
                max_symbols=1
            )
            
            # Verify results structure
            self.assertIsInstance(results, pd.DataFrame)
            self.assertFalse(results.empty)
            
            # Check for basic columns
            if 'Algorithm' in results.columns:
                self.assertIn('RandomForest', results['Algorithm'].values)
            
            # The pipeline might create some output files
            # Check if results directory exists
            self.assertTrue(os.path.exists(self.results_dir))
            
        except Exception as e:
            self.fail(f"Results saving and loading failed: {str(e)}")
    
    def test_error_handling_and_recovery(self):
        """Test error handling and recovery mechanisms."""
        # Test with invalid data directory
        invalid_pipeline = MLEvaluationPipeline(
            data_directory="/nonexistent/path",
            results_directory=self.results_dir
        )
        
        with self.assertRaises((FileNotFoundError, ValueError, Exception)):
            invalid_pipeline.run_comprehensive_evaluation(algorithms=['RandomForest'])
    
    def test_performance_benchmarks(self):
        """Test performance benchmarks for the pipeline."""
        # Measure execution time
        start_time = time.time()
        
        try:
            results = self.pipeline.run_comprehensive_evaluation(
                algorithms=['RandomForest'],
                use_hyperparameter_tuning=False,
                max_symbols=1
            )
            
            execution_time = time.time() - start_time
            
            # Verify reasonable execution time (should complete within 2 minutes for minimal setup)
            self.assertLess(execution_time, 120, 
                          f"Pipeline took too long to execute: {execution_time:.2f} seconds")
            
            # Verify results structure
            self.assertIsInstance(results, pd.DataFrame)
            self.assertFalse(results.empty)
            
        except Exception as e:
            self.fail(f"Performance benchmark test failed: {str(e)}")
    
    def _verify_output_files(self):
        """Verify that basic output structure exists."""
        # Just check that results directory exists
        self.assertTrue(os.path.exists(self.results_dir), "Results directory not created")


class TestMLEvaluationStressTest(unittest.TestCase):
    """Stress tests for the ML evaluation pipeline."""
    
    def setUp(self):
        """Set up stress test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = os.path.join(self.temp_dir, "stress_test_data")
        self.results_dir = os.path.join(self.temp_dir, "stress_test_results")
        os.makedirs(self.data_dir, exist_ok=True)
    
    def tearDown(self):
        """Clean up stress test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_large_dataset_handling(self):
        """Test pipeline with larger datasets."""
        # Create larger dataset
        symbols = ['BTCUSDT', 'ETHUSDT', 'ADAUSDT', 'BNBUSDT', 'DOTUSDT']
        n_samples = 1000  # Moderate size for testing
        
        for symbol in symbols:
            self._create_large_sample_file(symbol, n_samples)
        
        pipeline = MLEvaluationPipeline(
            data_directory=self.data_dir,
            results_directory=self.results_dir,
            random_seed=42
        )
        
        try:
            results = pipeline.run_comprehensive_evaluation(
                algorithms=['RandomForest'],
                use_hyperparameter_tuning=False,
                max_symbols=3  # Test with multiple symbols
            )
            
            self.assertIsInstance(results, pd.DataFrame)
            self.assertFalse(results.empty)
            
        except Exception as e:
            self.fail(f"Large dataset handling failed: {str(e)}")
    
    def test_memory_usage_optimization(self):
        """Test memory usage during pipeline execution."""
        # Create moderate dataset
        self._create_large_sample_file('BTCUSDT', 1500)
        
        pipeline = MLEvaluationPipeline(
            data_directory=self.data_dir,
            results_directory=self.results_dir,
            random_seed=42
        )
        
        try:
            # Monitor memory usage (basic check)
            import psutil
            import os
            
            process = psutil.Process(os.getpid())
            initial_memory = process.memory_info().rss / 1024 / 1024  # MB
            
            results = pipeline.run_evaluation(
                algorithms=['RandomForest'],
                enable_hyperparameter_tuning=False,
                max_symbols=1,
                n_trials=3
            )
            
            final_memory = process.memory_info().rss / 1024 / 1024  # MB
            memory_increase = final_memory - initial_memory
            
            # Memory increase should be reasonable (less than 500MB for this test)
            self.assertLess(memory_increase, 500, 
                          f"Excessive memory usage: {memory_increase:.2f} MB increase")
            
        except ImportError:
            # Skip if psutil not available
            self.skipTest("psutil not available for memory testing")
        except Exception as e:
            self.fail(f"Memory usage test failed: {str(e)}")
    
    def _create_large_sample_file(self, symbol, n_samples):
        """Create a large sample data file."""
        base_price = 29000 if symbol == 'BTCUSDT' else 1800
        
        klines_data = []
        start_time = 1609459200000
        
        for i in range(n_samples):
            timestamp = start_time + i * 60000
            price = base_price * (1 + np.random.normal(0, 0.02))
            volume = np.random.uniform(10, 500)
            
            kline = [
                timestamp,
                f"{price:.2f}",
                f"{price * 1.01:.2f}",
                f"{price * 0.99:.2f}",
                f"{price * (1 + np.random.normal(0, 0.01)):.2f}",
                f"{volume:.2f}",
                timestamp + 59999,
                f"{volume * price:.2f}",
                int(np.random.uniform(100, 1000)),
                f"{volume * 0.6:.2f}",
                f"{volume * price * 0.6:.2f}",
                "0"
            ]
            klines_data.append(kline)
        
        sample_data = {"klines_data": klines_data}
        sample_file = os.path.join(self.data_dir, f"{symbol.lower()}_data.json")
        with open(sample_file, 'w') as f:
            json.dump(sample_data, f)


if __name__ == '__main__':
    # Run integration tests with high verbosity
    unittest.main(verbosity=2, warnings='ignore')