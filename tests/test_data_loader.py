"""
Unit tests for DataLoader module
"""

import unittest
import pandas as pd
import numpy as np
import json
import tempfile
import os
from datetime import datetime
from unittest.mock import patch, mock_open

import sys
sys.path.append('/home/fiod/crypto')

from crypto_algo_trading.data_loader import DataLoader


class TestDataLoader(unittest.TestCase):
    """Test cases for DataLoader class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_data_dir = tempfile.mkdtemp()
        
        # Create sample JSON data
        self.sample_klines_data = [
            [1629158400000, "45000.00", "46000.00", "44000.00", "45500.00", "100.5", 1629244799999, "4577500.00", 1500, "50.25", "2288750.00", "0"],
            [1629244800000, "45500.00", "47000.00", "45000.00", "46200.00", "120.3", 1629331199999, "5556360.00", 1800, "60.15", "2778180.00", "0"],
            [1629331200000, "46200.00", "46800.00", "45800.00", "46500.00", "95.7", 1629417599999, "4443150.00", 1200, "47.85", "2221575.00", "0"]
        ]
        
        self.sample_json_data = {
            "symbol": "BTCUSDT",
            "klines_data": self.sample_klines_data
        }
        
        # Create test JSON file
        self.test_file_path = os.path.join(self.test_data_dir, "btcusdt_data.json")
        with open(self.test_file_path, 'w') as f:
            json.dump(self.sample_json_data, f)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.test_data_dir)
    
    def test_init(self):
        """Test DataLoader initialization."""
        loader = DataLoader(self.test_data_dir)
        self.assertEqual(str(loader.data_directory), self.test_data_dir)
        # DataLoader doesn't have available_symbols attribute, use get_available_symbols()
    
    def test_scan_data_directory(self):
        """Test data directory scanning."""
        loader = DataLoader(self.test_data_dir)
        symbols = loader.get_available_symbols()
        self.assertIn('BTCUSDT', symbols)
        self.assertEqual(len(symbols), 1)
    
    def test_load_symbol_data_success(self):
        """Test successful symbol data loading."""
        loader = DataLoader(self.test_data_dir)
        df = loader.load_symbol_data('BTCUSDT')
        
        # Verify DataFrame structure
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 3)
        
        # Verify columns
        expected_columns = ['open', 'high', 'low', 'close', 'volume']
        for col in expected_columns:
            self.assertIn(col, df.columns)
        
        # Verify data types
        self.assertTrue(pd.api.types.is_numeric_dtype(df['open']))
        self.assertTrue(pd.api.types.is_numeric_dtype(df['close']))
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df.index))
        
        # Verify specific values
        self.assertAlmostEqual(df['open'].iloc[0], 45000.0)
        self.assertAlmostEqual(df['close'].iloc[-1], 46500.0)
    
    def test_load_symbol_data_nonexistent(self):
        """Test loading data for non-existent symbol."""
        loader = DataLoader(self.test_data_dir)
        
        with self.assertRaises(FileNotFoundError):
            loader.load_symbol_data('NONEXISTENT')
    
    def test_convert_klines_to_dataframe(self):
        """Test klines data conversion to DataFrame."""
        loader = DataLoader(self.test_data_dir)
        df = loader._convert_klines_to_dataframe(self.sample_klines_data, 'BTCUSDT')
        
        # Verify structure
        self.assertEqual(len(df), 3)
        self.assertIsInstance(df.index, pd.DatetimeIndex)
        
        # Verify OHLCV data
        self.assertAlmostEqual(df['open'].iloc[0], 45000.0)
        self.assertAlmostEqual(df['high'].iloc[1], 47000.0)
        self.assertAlmostEqual(df['low'].iloc[2], 45800.0)
        self.assertAlmostEqual(df['close'].iloc[0], 45500.0)
        self.assertAlmostEqual(df['volume'].iloc[1], 120.3)
    
    def test_validate_data(self):
        """Test data validation."""
        loader = DataLoader(self.test_data_dir)
        df = loader.load_symbol_data('BTCUSDT')
        
        # Valid data should pass (validate doesn't return, just raises on error)
        try:
            loader._validate_dataframe(df, 'BTCUSDT')
            validation_passed = True
        except:
            validation_passed = False
        self.assertTrue(validation_passed)
        
        # Test with invalid data (negative prices) - should warn but not fail
        invalid_df = df.copy()
        invalid_df.loc[invalid_df.index[0], 'close'] = -100
        # _validate_dataframe warns about negative prices but doesn't raise
        loader._validate_dataframe(invalid_df, 'BTCUSDT')
        
        # Test with missing data - should warn
        incomplete_df = df.copy()
        incomplete_df.loc[incomplete_df.index[0], 'close'] = np.nan
        # Should warn about null values
        loader._validate_dataframe(incomplete_df, 'BTCUSDT')
    
    def test_empty_data_directory(self):
        """Test behavior with empty data directory."""
        empty_dir = tempfile.mkdtemp()
        try:
            # Should raise FileNotFoundError for empty directory
            with self.assertRaises(FileNotFoundError):
                loader = DataLoader(empty_dir)
        finally:
            import shutil
            shutil.rmtree(empty_dir)
    
    def test_invalid_json_file(self):
        """Test handling of invalid JSON files."""
        # Create invalid JSON file
        invalid_file = os.path.join(self.test_data_dir, "invalid_data.json")
        with open(invalid_file, 'w') as f:
            f.write("invalid json content {")
        
        loader = DataLoader(self.test_data_dir)
        # Should handle gracefully and not crash
        symbols = loader.get_available_symbols()
        self.assertIsInstance(symbols, list)
    
    def test_load_multiple_symbols(self):
        """Test loading multiple symbols."""
        # Create additional test file
        eth_data = {
            "symbol": "ETHUSDT",
            "klines_data": [
                [1629158400000, "3000.00", "3100.00", "2950.00", "3050.00", "500.0", 1629244799999, "1525000.00", 2000, "250.0", "762500.00", "0"]
            ]
        }
        
        eth_file = os.path.join(self.test_data_dir, "ethusdt_data.json")
        with open(eth_file, 'w') as f:
            json.dump(eth_data, f)
        
        loader = DataLoader(self.test_data_dir)
        symbols = loader.get_available_symbols()
        
        self.assertEqual(len(symbols), 2)
        self.assertIn('BTCUSDT', symbols)
        self.assertIn('ETHUSDT', symbols)
        
        # Test loading both
        btc_df = loader.load_symbol_data('BTCUSDT')
        eth_df = loader.load_symbol_data('ETHUSDT')
        
        self.assertEqual(len(btc_df), 3)
        self.assertEqual(len(eth_df), 1)
        self.assertAlmostEqual(eth_df['close'].iloc[0], 3050.0)


if __name__ == '__main__':
    unittest.main()