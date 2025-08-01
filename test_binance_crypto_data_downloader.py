#!/usr/bin/env python3
"""
Unit tests for BinanceCryptoDataDownloader
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import os
import json
import csv
import tempfile
import shutil
from datetime import datetime, timezone
from binance_crypto_data_downloader import BinanceCryptoDataDownloader


class TestBinanceCryptoDataDownloader(unittest.TestCase):
    """Test cases for BinanceCryptoDataDownloader class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create temporary directory for test outputs
        self.test_dir = tempfile.mkdtemp()
        self.downloader = BinanceCryptoDataDownloader(
            output_dir=self.test_dir,
            rate_limit_delay=0.01  # Minimal delay for testing
        )
    
    def tearDown(self):
        """Clean up test fixtures."""
        # Remove temporary directory
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
    
    def test_initialization(self):
        """Test proper initialization of BinanceCryptoDataDownloader."""
        self.assertIsNotNone(self.downloader.client)
        self.assertEqual(self.downloader.output_dir, self.test_dir)
        self.assertEqual(self.downloader.rate_limit_delay, 0.01)
        
        # Check directories were created
        self.assertTrue(os.path.exists(self.test_dir))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "json")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "csv")))
        
        # Check intervals dictionary
        self.assertIn('1d', self.downloader.intervals)
        self.assertIn('1h', self.downloader.intervals)
    
    @patch('binance_crypto_data_downloader.Spot')
    def test_get_exchange_info(self, mock_spot_class):
        """Test fetching exchange information."""
        # Mock exchange info response
        mock_exchange_info = {
            'timezone': 'UTC',
            'serverTime': 1699875600000,
            'symbols': [
                {
                    'symbol': 'BTCUSDT',
                    'status': 'TRADING',
                    'baseAsset': 'BTC',
                    'quoteAsset': 'USDT'
                }
            ]
        }
        
        mock_client = Mock()
        mock_client.exchange_info.return_value = mock_exchange_info
        mock_spot_class.return_value = mock_client
        
        downloader = BinanceCryptoDataDownloader(output_dir=self.test_dir)
        
        # Test
        result = downloader.get_exchange_info()
        
        # Assertions
        self.assertEqual(result['timezone'], 'UTC')
        self.assertEqual(len(result['symbols']), 1)
        mock_client.exchange_info.assert_called_once()
    
    @patch('binance_crypto_data_downloader.Spot')
    def test_get_top_trading_pairs_by_volume(self, mock_spot_class):
        """Test fetching top trading pairs by volume."""
        # Mock 24h ticker response
        mock_ticker_data = [
            {
                'symbol': 'BTCUSDT',
                'quoteVolume': '50000000.00',
                'count': 150000,
                'lastPrice': '45000.00',
                'priceChange': '1000.00',
                'priceChangePercent': '2.27'
            },
            {
                'symbol': 'ETHUSDT',
                'quoteVolume': '30000000.00',
                'count': 100000,
                'lastPrice': '3000.00',
                'priceChange': '100.00',
                'priceChangePercent': '3.45'
            },
            {
                'symbol': 'ADAUSDT',
                'quoteVolume': '500000.00',  # Too low volume
                'count': 5000,
                'lastPrice': '0.50',
                'priceChange': '0.01',
                'priceChangePercent': '2.04'
            }
        ]
        
        mock_client = Mock()
        mock_client.ticker_24hr.return_value = mock_ticker_data
        mock_spot_class.return_value = mock_client
        
        downloader = BinanceCryptoDataDownloader(output_dir=self.test_dir)
        
        # Test
        result = downloader.get_top_trading_pairs_by_volume(limit=10)
        
        # Assertions
        self.assertEqual(len(result), 2)  # Only BTC and ETH should qualify
        self.assertEqual(result[0]['symbol'], 'BTCUSDT')  # BTC should be first (higher volume)
        self.assertEqual(result[1]['symbol'], 'ETHUSDT')
        self.assertIn('baseAsset', result[0])
        self.assertEqual(result[0]['baseAsset'], 'BTC')
    
    @patch.object(BinanceCryptoDataDownloader, 'get_exchange_info')
    def test_get_symbol_info(self, mock_get_exchange_info):
        """Test getting symbol information."""
        # Mock exchange info
        mock_get_exchange_info.return_value = {
            'symbols': [
                {
                    'symbol': 'BTCUSDT',
                    'status': 'TRADING',
                    'baseAsset': 'BTC',
                    'quoteAsset': 'USDT',
                    'baseAssetPrecision': 8,
                    'quotePrecision': 8
                },
                {
                    'symbol': 'ETHUSDT',
                    'status': 'TRADING',
                    'baseAsset': 'ETH',
                    'quoteAsset': 'USDT'
                }
            ]
        }
        
        # Test existing symbol
        result = self.downloader.get_symbol_info('BTCUSDT')
        self.assertIsNotNone(result)
        self.assertEqual(result['symbol'], 'BTCUSDT')
        self.assertEqual(result['baseAsset'], 'BTC')
        
        # Test non-existing symbol
        result = self.downloader.get_symbol_info('NONEXISTENT')
        self.assertIsNone(result)
    
    @patch('binance_crypto_data_downloader.Spot')
    def test_get_klines_data(self, mock_spot_class):
        """Test fetching klines data."""
        # Mock klines response
        mock_klines = [
            [
                1699875600000,  # Open time
                "45000.00",     # Open
                "45500.00",     # High
                "44500.00",     # Low
                "45200.00",     # Close
                "100.50",       # Volume
                1699879199999,  # Close time
                "4530000.00",   # Quote asset volume
                2500,           # Number of trades
                "50.25",        # Taker buy base asset volume
                "2265000.00"    # Taker buy quote asset volume
            ]
        ]
        
        mock_client = Mock()
        mock_client.klines.return_value = mock_klines
        mock_spot_class.return_value = mock_client
        
        downloader = BinanceCryptoDataDownloader(output_dir=self.test_dir)
        
        # Test
        result = downloader.get_klines_data('BTCUSDT', '1d')
        
        # Assertions
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][0], 1699875600000)  # Open time
        self.assertEqual(result[0][1], "45000.00")     # Open price
        mock_client.klines.assert_called_once()
    
    @patch.object(BinanceCryptoDataDownloader, 'get_klines_data')
    def test_get_all_historical_data(self, mock_get_klines):
        """Test getting all historical data."""
        # Mock multiple batches of klines
        batch1 = [[i, "100.00", "101.00", "99.00", "100.50", "10.0", i+60000, "1000.0", 100, "5.0", "500.0"] 
                  for i in range(1000)]
        batch2 = [[i+1000, "100.50", "101.50", "99.50", "101.00", "10.0", i+60000+1000, "1000.0", 100, "5.0", "500.0"] 
                  for i in range(500)]  # Smaller batch indicates end
        
        mock_get_klines.side_effect = [batch1, batch2]
        
        # Test
        start_date = datetime(2023, 1, 1)
        result = self.downloader.get_all_historical_data('BTCUSDT', '1d', start_date)
        
        # Assertions
        self.assertEqual(len(result), 1500)  # 1000 + 500
        self.assertEqual(mock_get_klines.call_count, 2)
    
    def test_save_to_json(self):
        """Test saving data to JSON file."""
        # Test data
        test_data = {
            'symbol': 'BTCUSDT',
            'interval': '1d',
            'total_records': 100
        }
        
        # Save
        self.downloader.save_to_json(test_data, 'test_data')
        
        # Verify
        filepath = os.path.join(self.test_dir, "json", "test_data.json")
        self.assertTrue(os.path.exists(filepath))
        
        # Read and verify content
        with open(filepath, 'r') as f:
            saved_data = json.load(f)
        
        self.assertEqual(saved_data['symbol'], 'BTCUSDT')
        self.assertEqual(saved_data['interval'], '1d')
        self.assertEqual(saved_data['total_records'], 100)
    
    def test_save_klines_to_csv(self):
        """Test saving klines data to CSV file."""
        # Test klines data
        test_klines = [
            [
                1699875600000,  # timestamp
                "45000.00",     # open
                "45500.00",     # high
                "44500.00",     # low
                "45200.00",     # close
                "100.50",       # volume
                1699879199999,  # close_time
                "4530000.00",   # quote_asset_volume
                2500,           # number_of_trades
                "50.25",        # taker_buy_base_asset_volume
                "2265000.00"    # taker_buy_quote_asset_volume
            ]
        ]
        
        # Save
        self.downloader.save_klines_to_csv(test_klines, 'BTCUSDT')
        
        # Verify
        filepath = os.path.join(self.test_dir, "csv", "btcusdt_klines.csv")
        self.assertTrue(os.path.exists(filepath))
        
        # Read and verify content
        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        self.assertEqual(len(rows), 1)
        self.assertEqual(float(rows[0]['open']), 45000.00)
        self.assertEqual(float(rows[0]['high']), 45500.00)
        self.assertEqual(float(rows[0]['close']), 45200.00)
        self.assertIn('timestamp', rows[0])
        self.assertIn('date', rows[0])
    
    def test_save_empty_klines_to_csv(self):
        """Test saving empty klines data to CSV."""
        # Save empty data
        self.downloader.save_klines_to_csv([], 'EMPTYCOIN')
        
        # Verify file was created with headers only
        filepath = os.path.join(self.test_dir, "csv", "emptycoin_klines.csv")
        self.assertTrue(os.path.exists(filepath))
        
        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        self.assertEqual(len(rows), 0)
    
    @patch.object(BinanceCryptoDataDownloader, 'get_symbol_info')
    @patch.object(BinanceCryptoDataDownloader, 'get_all_historical_data')
    @patch.object(BinanceCryptoDataDownloader, 'save_to_json')
    @patch.object(BinanceCryptoDataDownloader, 'save_klines_to_csv')
    def test_download_symbol_data_success(self, mock_save_csv, mock_save_json, 
                                         mock_get_historical, mock_get_symbol_info):
        """Test successful download of symbol data."""
        # Mock data
        mock_ticker_info = {
            'symbol': 'BTCUSDT',
            'baseAsset': 'BTC',
            'lastPrice': '45000.00',
            'volume': '1000.00',
            'quoteVolume': '45000000.00',
            'priceChange': '1000.00',
            'priceChangePercent': '2.27'
        }
        
        mock_symbol_info = {
            'symbol': 'BTCUSDT',
            'status': 'TRADING',
            'baseAsset': 'BTC',
            'quoteAsset': 'USDT'
        }
        
        mock_klines = [
            [1699875600000, "45000.00", "45500.00", "44500.00", "45200.00", "100.50", 
             1699879199999, "4530000.00", 2500, "50.25", "2265000.00"]
        ]
        
        mock_get_symbol_info.return_value = mock_symbol_info
        mock_get_historical.return_value = mock_klines
        
        # Test
        result = self.downloader.download_symbol_data(mock_ticker_info, '1d')
        
        # Assertions
        self.assertIsNotNone(result)
        self.assertEqual(result['symbol'], 'BTCUSDT')
        self.assertEqual(result['base_asset'], 'BTC')
        self.assertEqual(result['total_records'], 1)
        
        # Verify methods were called
        mock_get_symbol_info.assert_called_once_with('BTCUSDT')
        mock_get_historical.assert_called_once()
        mock_save_json.assert_called_once()
        mock_save_csv.assert_called_once()
    
    @patch.object(BinanceCryptoDataDownloader, 'get_symbol_info')
    def test_download_symbol_data_failure(self, mock_get_symbol_info):
        """Test handling of failed symbol data download."""
        # Mock ticker info
        mock_ticker_info = {
            'symbol': 'FAKECOIN',
            'baseAsset': 'FAKE'
        }
        
        # Make symbol info return None (symbol not found)
        mock_get_symbol_info.return_value = None
        
        # Test
        result = self.downloader.download_symbol_data(mock_ticker_info, '1d')
        
        # Assertions
        self.assertIsNone(result)
    
    @patch.object(BinanceCryptoDataDownloader, 'get_top_trading_pairs_by_volume')
    @patch.object(BinanceCryptoDataDownloader, 'download_symbol_data')
    @patch.object(BinanceCryptoDataDownloader, 'save_to_json')
    def test_download_top_symbols_data(self, mock_save_json, mock_download_symbol, mock_get_top):
        """Test downloading data for top symbols."""
        # Mock data
        mock_pairs = [
            {'symbol': 'BTCUSDT', 'baseAsset': 'BTC'},
            {'symbol': 'ETHUSDT', 'baseAsset': 'ETH'}
        ]
        
        mock_get_top.return_value = mock_pairs
        
        # First symbol succeeds, second fails
        mock_download_symbol.side_effect = [
            {'symbol': 'BTCUSDT', 'total_records': 100},
            None
        ]
        
        # Test
        result = self.downloader.download_top_symbols_data(limit=2, interval='1d')
        
        # Assertions
        self.assertEqual(result['total_symbols'], 2)
        self.assertEqual(result['successful_downloads'], 1)
        self.assertEqual(result['failed_downloads'], 1)
        self.assertIn('BTCUSDT', result['successful_symbols'])
        self.assertIn('ETHUSDT', result['failed_symbols'])
        self.assertEqual(result['interval'], '1d')
        
        # Verify save_to_json was called for summary
        mock_save_json.assert_called()
    
    @patch.object(BinanceCryptoDataDownloader, 'get_top_trading_pairs_by_volume')
    def test_download_top_symbols_data_no_pairs(self, mock_get_top):
        """Test handling when no trading pairs are returned."""
        mock_get_top.return_value = []
        
        # Test
        with self.assertRaises(ValueError) as context:
            self.downloader.download_top_symbols_data(limit=10)
        
        self.assertIn("Failed to fetch top trading pairs", str(context.exception))
    
    @patch.object(BinanceCryptoDataDownloader, 'get_exchange_info')
    def test_get_available_symbols(self, mock_get_exchange_info):
        """Test getting available USDT symbols."""
        # Mock exchange info
        mock_get_exchange_info.return_value = {
            'symbols': [
                {'symbol': 'BTCUSDT', 'status': 'TRADING'},
                {'symbol': 'ETHUSDT', 'status': 'TRADING'},
                {'symbol': 'ADAUSDT', 'status': 'BREAK'},  # Not trading
                {'symbol': 'BTCBUSD', 'status': 'TRADING'}  # Not USDT
            ]
        }
        
        # Test
        result = self.downloader.get_available_symbols()
        
        # Assertions
        self.assertEqual(len(result), 2)  # Only BTCUSDT and ETHUSDT
        self.assertIn('BTCUSDT', result)
        self.assertIn('ETHUSDT', result)
        self.assertNotIn('ADAUSDT', result)  # Excluded due to status
        self.assertNotIn('BTCBUSD', result)  # Excluded due to quote asset


class TestIntegration(unittest.TestCase):
    """Integration tests with actual API calls (use sparingly)."""
    
    @unittest.skipUnless(os.environ.get('RUN_INTEGRATION_TESTS', False),
                         "Integration tests are disabled by default")
    def test_real_binance_api_call(self):
        """Test with actual API call to Binance."""
        with tempfile.TemporaryDirectory() as temp_dir:
            downloader = BinanceCryptoDataDownloader(
                output_dir=temp_dir,
                rate_limit_delay=0.5
            )
            
            # Just get exchange info to test connectivity
            exchange_info = downloader.get_exchange_info()
            
            self.assertIn('symbols', exchange_info)
            self.assertGreater(len(exchange_info['symbols']), 0)
    
    @unittest.skipUnless(os.environ.get('RUN_INTEGRATION_TESTS', False),
                         "Integration tests are disabled by default")
    def test_real_klines_data(self):
        """Test with actual klines data call."""
        with tempfile.TemporaryDirectory() as temp_dir:
            downloader = BinanceCryptoDataDownloader(
                output_dir=temp_dir,
                rate_limit_delay=0.5
            )
            
            # Get small amount of klines data for BTCUSDT
            klines = downloader.get_klines_data('BTCUSDT', '1d', limit=10)
            
            self.assertGreater(len(klines), 0)
            self.assertEqual(len(klines[0]), 11)  # Klines have 11 fields


if __name__ == '__main__':
    unittest.main()