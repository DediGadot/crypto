#!/usr/bin/env python3
"""
Unit tests for CryptoDataDownloader
"""

import unittest
from unittest.mock import Mock, patch, MagicMock, call
import os
import json
import csv
import tempfile
import shutil
from datetime import datetime, timezone
from crypto_data_downloader import CryptoDataDownloader


class TestCryptoDataDownloader(unittest.TestCase):
    """Test cases for CryptoDataDownloader class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create temporary directory for test outputs
        self.test_dir = tempfile.mkdtemp()
        self.downloader = CryptoDataDownloader(
            output_dir=self.test_dir,
            rate_limit_delay=0.01  # Minimal delay for testing
        )
    
    def tearDown(self):
        """Clean up test fixtures."""
        # Remove temporary directory
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
    
    def test_initialization(self):
        """Test proper initialization of CryptoDataDownloader."""
        self.assertIsNotNone(self.downloader.cg)
        self.assertEqual(self.downloader.output_dir, self.test_dir)
        self.assertEqual(self.downloader.rate_limit_delay, 0.01)
        
        # Check directories were created
        self.assertTrue(os.path.exists(self.test_dir))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "json")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "csv")))
    
    @patch.dict(os.environ, {'COINGECKO_API_KEY': 'test-demo-key'})
    @patch('crypto_data_downloader.CoinGeckoAPI')
    def test_initialization_with_env_api_key(self, mock_cg_class):
        """Test initialization with API key from environment variable."""
        mock_cg = Mock()
        mock_cg_class.return_value = mock_cg
        
        # Create new instance to test env variable
        downloader = CryptoDataDownloader(output_dir=self.test_dir)
        
        # Should have called with demo_api_key parameter
        mock_cg_class.assert_called_once_with(demo_api_key='test-demo-key')
    
    @patch('crypto_data_downloader.CoinGeckoAPI')
    def test_initialization_with_pro_api_key(self, mock_cg_class):
        """Test initialization with Pro API key."""
        mock_cg = Mock()
        mock_cg_class.return_value = mock_cg
        
        # Create instance with Pro API key
        downloader = CryptoDataDownloader(
            output_dir=self.test_dir,
            api_key='CG-pro-test-key'
        )
        
        # Should have called with api_key parameter
        mock_cg_class.assert_called_once_with(api_key='CG-pro-test-key')
    
    @patch('crypto_data_downloader.CoinGeckoAPI')
    def test_get_top_coins_by_market_cap(self, mock_cg_class):
        """Test fetching top coins by market cap."""
        # Mock API response
        mock_coins = [
            {
                'id': 'bitcoin',
                'symbol': 'btc',
                'name': 'Bitcoin',
                'market_cap_rank': 1
            },
            {
                'id': 'ethereum',
                'symbol': 'eth',
                'name': 'Ethereum',
                'market_cap_rank': 2
            }
        ]
        
        mock_cg = Mock()
        mock_cg.get_coins_markets.return_value = mock_coins
        mock_cg_class.return_value = mock_cg
        
        downloader = CryptoDataDownloader(output_dir=self.test_dir, rate_limit_delay=0.01)
        
        # Test
        result = downloader.get_top_coins_by_market_cap(limit=2)
        
        # Assertions
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['id'], 'bitcoin')
        self.assertEqual(result[1]['id'], 'ethereum')
        mock_cg.get_coins_markets.assert_called_once_with(
            vs_currency='usd',
            order='market_cap_desc',
            per_page=2,
            page=1,
            sparkline=False
        )
    
    @patch('crypto_data_downloader.CoinGeckoAPI')
    def test_get_coin_info(self, mock_cg_class):
        """Test fetching coin information."""
        # Mock API response
        mock_info = {
            'id': 'bitcoin',
            'symbol': 'btc',
            'name': 'Bitcoin',
            'genesis_date': '2009-01-03'
        }
        
        mock_cg = Mock()
        mock_cg.get_coin_by_id.return_value = mock_info
        mock_cg_class.return_value = mock_cg
        
        downloader = CryptoDataDownloader(output_dir=self.test_dir, rate_limit_delay=0.01)
        
        # Test
        result = downloader.get_coin_info('bitcoin')
        
        # Assertions
        self.assertEqual(result['id'], 'bitcoin')
        self.assertEqual(result['genesis_date'], '2009-01-03')
        mock_cg.get_coin_by_id.assert_called_once()
    
    @patch('crypto_data_downloader.CoinGeckoAPI')
    def test_get_historical_data(self, mock_cg_class):
        """Test fetching historical data."""
        # Mock API response
        mock_data = {
            'prices': [[1609459200000, 29000], [1609545600000, 33000]],
            'market_caps': [[1609459200000, 539000000000], [1609545600000, 613000000000]],
            'total_volumes': [[1609459200000, 68000000000], [1609545600000, 72000000000]]
        }
        
        mock_cg = Mock()
        mock_cg.get_coin_market_chart_range_by_id.return_value = mock_data
        mock_cg_class.return_value = mock_cg
        
        downloader = CryptoDataDownloader(output_dir=self.test_dir, rate_limit_delay=0.01)
        
        # Test
        from_ts = 1609459200
        to_ts = 1609545600
        result = downloader.get_historical_data('bitcoin', from_ts, to_ts)
        
        # Assertions
        self.assertIn('prices', result)
        self.assertIn('market_caps', result)
        self.assertIn('total_volumes', result)
        self.assertEqual(len(result['prices']), 2)
        mock_cg.get_coin_market_chart_range_by_id.assert_called_once_with(
            id='bitcoin',
            vs_currency='usd',
            from_timestamp=from_ts,
            to_timestamp=to_ts
        )
    
    @patch.object(CryptoDataDownloader, 'get_coin_info')
    def test_get_coin_inception_date_with_genesis(self, mock_get_info):
        """Test getting coin inception date when genesis date is available."""
        # Mock coin info with genesis date
        mock_get_info.return_value = {
            'id': 'bitcoin',
            'genesis_date': '2009-01-03'
        }
        
        # Test
        result = self.downloader.get_coin_inception_date('bitcoin')
        
        # Assertions
        self.assertIsInstance(result, datetime)
        self.assertEqual(result.year, 2009)
        self.assertEqual(result.month, 1)
        self.assertEqual(result.day, 3)
    
    @patch.object(CryptoDataDownloader, 'get_coin_info')
    def test_get_coin_inception_date_without_genesis(self, mock_get_info):
        """Test getting coin inception date when genesis date is not available."""
        # Mock coin info without genesis date
        mock_get_info.return_value = {
            'id': 'newcoin'
        }
        
        # Test
        result = self.downloader.get_coin_inception_date('newcoin')
        
        # Assertions
        self.assertIsInstance(result, datetime)
        self.assertEqual(result.year, 2009)  # Default fallback
    
    def test_save_to_json(self):
        """Test saving data to JSON file."""
        # Test data
        test_data = {
            'coin_id': 'bitcoin',
            'symbol': 'btc',
            'data_points': 100
        }
        
        # Save
        self.downloader.save_to_json(test_data, 'test_coin')
        
        # Verify
        filepath = os.path.join(self.test_dir, "json", "test_coin.json")
        self.assertTrue(os.path.exists(filepath))
        
        # Read and verify content
        with open(filepath, 'r') as f:
            saved_data = json.load(f)
        
        self.assertEqual(saved_data['coin_id'], 'bitcoin')
        self.assertEqual(saved_data['symbol'], 'btc')
        self.assertEqual(saved_data['data_points'], 100)
    
    def test_save_to_csv(self):
        """Test saving historical data to CSV file."""
        # Test data
        test_data = {
            'prices': [
                [1609459200000, 29000.5],
                [1609545600000, 33000.75]
            ],
            'market_caps': [
                [1609459200000, 539000000000],
                [1609545600000, 613000000000]
            ],
            'total_volumes': [
                [1609459200000, 68000000000],
                [1609545600000, 72000000000]
            ]
        }
        
        # Save
        self.downloader.save_to_csv(test_data, 'bitcoin', 'btc')
        
        # Verify
        filepath = os.path.join(self.test_dir, "csv", "bitcoin_btc.csv")
        self.assertTrue(os.path.exists(filepath))
        
        # Read and verify content
        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        self.assertEqual(len(rows), 2)
        self.assertEqual(float(rows[0]['price_usd']), 29000.5)
        self.assertEqual(float(rows[1]['price_usd']), 33000.75)
        self.assertIn('timestamp', rows[0])
        self.assertIn('date', rows[0])
        self.assertIn('market_cap_usd', rows[0])
        self.assertIn('volume_usd', rows[0])
    
    @patch.object(CryptoDataDownloader, 'get_coin_inception_date')
    @patch.object(CryptoDataDownloader, 'get_historical_data')
    @patch.object(CryptoDataDownloader, 'save_to_json')
    @patch.object(CryptoDataDownloader, 'save_to_csv')
    def test_download_coin_data_success(self, mock_save_csv, mock_save_json, 
                                      mock_get_historical, mock_get_inception):
        """Test successful download of coin data."""
        # Mock data
        mock_coin = {
            'id': 'bitcoin',
            'symbol': 'btc',
            'name': 'Bitcoin',
            'market_cap_rank': 1
        }
        
        mock_get_inception.return_value = datetime(2009, 1, 3)
        mock_get_historical.return_value = {
            'prices': [[1609459200000, 29000]],
            'market_caps': [[1609459200000, 539000000000]],
            'total_volumes': [[1609459200000, 68000000000]]
        }
        
        # Test
        result = self.downloader.download_coin_data(mock_coin)
        
        # Assertions
        self.assertIsNotNone(result)
        self.assertEqual(result['coin_id'], 'bitcoin')
        self.assertEqual(result['symbol'], 'btc')
        self.assertEqual(result['data_points'], 1)
        
        # Verify methods were called
        mock_get_inception.assert_called_once_with('bitcoin')
        mock_get_historical.assert_called_once()
        mock_save_json.assert_called_once()
        mock_save_csv.assert_called_once()
    
    @patch.object(CryptoDataDownloader, 'get_coin_inception_date')
    def test_download_coin_data_failure(self, mock_get_inception):
        """Test handling of failed coin data download."""
        # Mock data
        mock_coin = {
            'id': 'fakecoin',
            'symbol': 'fake',
            'name': 'Fake Coin',
            'market_cap_rank': 999
        }
        
        # Make inception date raise an exception
        mock_get_inception.side_effect = Exception("API Error")
        
        # Test
        result = self.downloader.download_coin_data(mock_coin)
        
        # Assertions
        self.assertIsNone(result)
    
    @patch.object(CryptoDataDownloader, 'get_top_coins_by_market_cap')
    @patch.object(CryptoDataDownloader, 'download_coin_data')
    @patch.object(CryptoDataDownloader, 'save_to_json')
    def test_download_top_coins_data(self, mock_save_json, mock_download_coin, mock_get_top):
        """Test downloading data for top coins."""
        # Mock data
        mock_coins = [
            {'id': 'bitcoin', 'symbol': 'btc', 'name': 'Bitcoin', 'market_cap_rank': 1},
            {'id': 'ethereum', 'symbol': 'eth', 'name': 'Ethereum', 'market_cap_rank': 2}
        ]
        
        mock_get_top.return_value = mock_coins
        
        # First coin succeeds, second fails
        mock_download_coin.side_effect = [
            {'coin_id': 'bitcoin', 'data_points': 100},
            None
        ]
        
        # Test
        result = self.downloader.download_top_coins_data(limit=2)
        
        # Assertions
        self.assertEqual(result['total_coins'], 2)
        self.assertEqual(result['successful_downloads'], 1)
        self.assertEqual(result['failed_downloads'], 1)
        self.assertIn('bitcoin', result['successful_coins'])
        self.assertIn('ethereum', result['failed_coins'])
        
        # Verify save_to_json was called for summary
        mock_save_json.assert_called()
    
    @patch.object(CryptoDataDownloader, 'get_top_coins_by_market_cap')
    def test_download_top_coins_data_no_coins(self, mock_get_top):
        """Test handling when no coins are returned."""
        mock_get_top.return_value = []
        
        # Test
        with self.assertRaises(ValueError) as context:
            self.downloader.download_top_coins_data(limit=10)
        
        self.assertIn("Failed to fetch top coins", str(context.exception))
    
    def test_empty_csv_data(self):
        """Test handling of empty historical data when saving to CSV."""
        # Test with empty data
        empty_data = {
            'prices': [],
            'market_caps': [],
            'total_volumes': []
        }
        
        # This should not raise an exception
        self.downloader.save_to_csv(empty_data, 'emptycoin', 'empty')
        
        # Verify file was created
        filepath = os.path.join(self.test_dir, "csv", "emptycoin_empty.csv")
        self.assertTrue(os.path.exists(filepath))
        
        # Read and verify it only has headers
        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        self.assertEqual(len(rows), 0)


class TestIntegration(unittest.TestCase):
    """Integration tests with actual API calls (use sparingly)."""
    
    @unittest.skipUnless(os.environ.get('RUN_INTEGRATION_TESTS', False),
                         "Integration tests are disabled by default")
    def test_real_api_call(self):
        """Test with actual API call to CoinGecko."""
        with tempfile.TemporaryDirectory() as temp_dir:
            downloader = CryptoDataDownloader(
                output_dir=temp_dir,
                rate_limit_delay=1.5
            )
            
            # Just get top 3 coins to minimize API calls
            coins = downloader.get_top_coins_by_market_cap(limit=3)
            
            self.assertGreater(len(coins), 0)
            self.assertIn('id', coins[0])
            self.assertIn('symbol', coins[0])
            self.assertIn('market_cap_rank', coins[0])


if __name__ == '__main__':
    unittest.main()