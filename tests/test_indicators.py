"""
Unit tests for TechnicalIndicators module
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
sys.path.append('/home/fiod/crypto')

from crypto_algo_trading.indicators import TechnicalIndicators


class TestTechnicalIndicators(unittest.TestCase):
    """Test cases for TechnicalIndicators class."""
    
    def setUp(self):
        """Set up test fixtures with sample OHLCV data."""
        # Create sample price data with known patterns
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        
        # Create synthetic price data with trends and patterns
        np.random.seed(42)  # For reproducible tests
        base_price = 100
        price_changes = np.random.normal(0, 2, 100)
        prices = [base_price]
        
        for change in price_changes[1:]:
            new_price = prices[-1] + change
            prices.append(max(new_price, 1))  # Ensure positive prices
        
        # Create OHLCV data
        self.sample_data = pd.DataFrame({
            'open': [p * (1 + np.random.uniform(-0.01, 0.01)) for p in prices],
            'high': [p * (1 + np.random.uniform(0, 0.02)) for p in prices],
            'low': [p * (1 + np.random.uniform(-0.02, 0)) for p in prices],
            'close': prices,
            'volume': [1000 + np.random.randint(-200, 200) for _ in range(100)]
        }, index=dates)
        
        # Ensure high >= low and OHLC relationships are valid
        for i in range(len(self.sample_data)):
            row = self.sample_data.iloc[i]
            high = max(row['open'], row['high'], row['low'], row['close'])
            low = min(row['open'], row['high'], row['low'], row['close'])
            self.sample_data.iloc[i, self.sample_data.columns.get_loc('high')] = high
            self.sample_data.iloc[i, self.sample_data.columns.get_loc('low')] = low
        
        self.indicators = TechnicalIndicators(self.sample_data)
    
    def test_init(self):
        """Test TechnicalIndicators initialization."""
        self.assertIsInstance(self.indicators.open, pd.Series)
        self.assertIsInstance(self.indicators.high, pd.Series)
        self.assertIsInstance(self.indicators.low, pd.Series)
        self.assertIsInstance(self.indicators.close, pd.Series)
        self.assertIsInstance(self.indicators.volume, pd.Series)
        
        # Test that data is properly assigned
        self.assertEqual(len(self.indicators.close), 100)
        self.assertTrue((self.indicators.close > 0).all())
    
    def test_sma(self):
        """Test Simple Moving Average calculation."""
        sma_20 = self.indicators.sma(20)
        
        # Check that result is a pandas Series
        self.assertIsInstance(sma_20, pd.Series)
        
        # Check that first 19 values are NaN (not enough data)
        self.assertTrue(pd.isna(sma_20.iloc[:19]).all())
        
        # Check that 20th value is the average of first 20 closes
        expected_sma_20 = self.sample_data['close'].iloc[:20].mean()
        self.assertAlmostEqual(sma_20.iloc[19], expected_sma_20, places=6)
        
        # Test different periods
        sma_10 = self.indicators.sma(10)
        self.assertTrue(pd.isna(sma_10.iloc[:9]).all())
        self.assertFalse(pd.isna(sma_10.iloc[9]))
    
    def test_ema(self):
        """Test Exponential Moving Average calculation."""
        ema_12 = self.indicators.ema(12)
        
        self.assertIsInstance(ema_12, pd.Series)
        self.assertEqual(len(ema_12), len(self.sample_data))
        
        # EMA should not have NaN values after the first value
        self.assertFalse(pd.isna(ema_12.iloc[1:]).any())
        
        # EMA should be smoother than price (less volatile)
        price_volatility = self.sample_data['close'].std()
        ema_volatility = ema_12.dropna().std()
        self.assertLess(ema_volatility, price_volatility)
    
    def test_rsi(self):
        """Test Relative Strength Index calculation."""
        rsi = self.indicators.rsi(14)
        
        self.assertIsInstance(rsi, pd.Series)
        
        # RSI should be between 0 and 100
        valid_rsi = rsi.dropna()
        self.assertTrue((valid_rsi >= 0).all())
        self.assertTrue((valid_rsi <= 100).all())
        
        # With EWM, RSI starts calculating from the first value
        # So we might not have NaN values for all first 14
        # Just check that we have some values
        self.assertGreater(rsi.dropna().count(), 0)
    
    def test_macd(self):
        """Test MACD calculation."""
        macd_line, signal_line, histogram = self.indicators.macd()
        
        # Check that all outputs are Series
        self.assertIsInstance(macd_line, pd.Series)
        self.assertIsInstance(signal_line, pd.Series)
        self.assertIsInstance(histogram, pd.Series)
        
        # Check that histogram = macd - signal
        diff = macd_line - signal_line
        histogram_clean = histogram.dropna()
        diff_clean = diff.dropna()
        
        # Should be approximately equal (allowing for small numerical differences)
        self.assertTrue(np.allclose(histogram_clean, diff_clean, rtol=1e-10))
    
    def test_bollinger_bands(self):
        """Test Bollinger Bands calculation."""
        upper, middle, lower = self.indicators.bbands(20, 2.0)
        
        self.assertIsInstance(upper, pd.Series)
        self.assertIsInstance(middle, pd.Series)
        self.assertIsInstance(lower, pd.Series)
        
        # Upper should be greater than middle, middle greater than lower
        valid_data = ~(pd.isna(upper) | pd.isna(middle) | pd.isna(lower))
        self.assertTrue((upper[valid_data] >= middle[valid_data]).all())
        self.assertTrue((middle[valid_data] >= lower[valid_data]).all())
        
        # Middle band should equal SMA
        sma_20 = self.indicators.sma(20)
        middle_clean = middle.dropna()
        sma_clean = sma_20.dropna()
        self.assertTrue(np.allclose(middle_clean, sma_clean, rtol=1e-10))
    
    def test_atr(self):
        """Test Average True Range calculation."""
        atr = self.indicators.atr(14)
        
        self.assertIsInstance(atr, pd.Series)
        
        # ATR should be positive
        atr_clean = atr.dropna()
        self.assertTrue((atr_clean > 0).all())
        
        # Test with different period
        atr_21 = self.indicators.atr(21)
        self.assertIsInstance(atr_21, pd.Series)
    
    def test_stochastic(self):
        """Test Stochastic Oscillator calculation."""
        k, d = self.indicators.stoch()
        
        self.assertIsInstance(k, pd.Series)
        self.assertIsInstance(d, pd.Series)
        
        # Both should be between 0 and 100
        k_clean = k.dropna()
        d_clean = d.dropna()
        
        self.assertTrue((k_clean >= 0).all())
        self.assertTrue((k_clean <= 100).all())
        self.assertTrue((d_clean >= 0).all())
        self.assertTrue((d_clean <= 100).all())
    
    def test_adx(self):
        """Test Average Directional Index calculation."""
        # ADX requires TA-Lib or pandas-ta, so expect NotImplementedError
        with self.assertRaises(NotImplementedError):
            adx = self.indicators.adx(14)
    
    def test_williams_r(self):
        """Test Williams %R calculation."""
        williams_r = self.indicators.williams_r(14)
        
        self.assertIsInstance(williams_r, pd.Series)
        
        # Williams %R should be between -100 and 0
        wr_clean = williams_r.dropna()
        self.assertTrue((wr_clean >= -100).all())
        self.assertTrue((wr_clean <= 0).all())
    
    def test_obv(self):
        """Test On-Balance Volume calculation."""
        obv = self.indicators.obv()
        
        self.assertIsInstance(obv, pd.Series)
        self.assertEqual(len(obv), len(self.sample_data))
        
        # OBV should start at 0
        self.assertEqual(obv.iloc[0], 0)
        
        # Test the calculation logic manually for first few values
        expected_obv_1 = self.sample_data['volume'].iloc[1] if self.sample_data['close'].iloc[1] > self.sample_data['close'].iloc[0] else -self.sample_data['volume'].iloc[1]
        self.assertEqual(obv.iloc[1], expected_obv_1)
    
    def test_vwap(self):
        """Test Volume Weighted Average Price calculation."""
        vwap = self.indicators.vwap()
        
        self.assertIsInstance(vwap, pd.Series)
        
        # VWAP should be positive
        vwap_clean = vwap.dropna()
        self.assertTrue((vwap_clean > 0).all())
        
        # VWAP should be close to price range
        price_min = self.sample_data['low'].min()
        price_max = self.sample_data['high'].max()
        self.assertTrue((vwap_clean >= price_min * 0.9).all())
        self.assertTrue((vwap_clean <= price_max * 1.1).all())
    
    def test_cci(self):
        """Test Commodity Channel Index calculation."""
        cci = self.indicators.cci(20)
        
        self.assertIsInstance(cci, pd.Series)
        
        # CCI typically ranges from -300 to +300, but can go beyond
        cci_clean = cci.dropna()
        self.assertTrue(len(cci_clean) > 0)
        
        # Check that values are reasonable (not infinite or extremely large)
        self.assertTrue((np.abs(cci_clean) < 10000).all())
    
    def test_invalid_input(self):
        """Test behavior with invalid inputs."""
        # Test with negative period
        with self.assertRaises(ValueError):
            self.indicators.sma(-1)
        
        # Test with zero period
        with self.assertRaises(ValueError):
            self.indicators.sma(0)
        
        # Test with period larger than data
        result = self.indicators.sma(200)  # More than 100 data points
        self.assertTrue(pd.isna(result).all())
    
    def test_empty_data(self):
        """Test behavior with empty data."""
        empty_data = pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
        
        # Should raise ValueError for empty DataFrame
        with self.assertRaises(ValueError):
            empty_indicators = TechnicalIndicators(empty_data)
    
    def test_insufficient_data(self):
        """Test behavior with insufficient data."""
        # Create data with only 5 rows
        small_data = self.sample_data.head(5)
        small_indicators = TechnicalIndicators(small_data)
        
        # Should handle gracefully
        sma_20 = small_indicators.sma(20)
        self.assertTrue(pd.isna(sma_20).all())
        
        # But should work with smaller periods
        sma_3 = small_indicators.sma(3)
        self.assertFalse(pd.isna(sma_3.iloc[2]))
    
    def test_missing_columns(self):
        """Test behavior with missing columns."""
        incomplete_data = self.sample_data[['close', 'volume']].copy()
        
        # Should raise ValueError for missing required columns
        with self.assertRaises(ValueError):
            incomplete_indicators = TechnicalIndicators(incomplete_data)
    
    def test_data_consistency(self):
        """Test that calculated indicators maintain data consistency."""
        # Test that SMA of different periods maintain proper relationship
        sma_10 = self.indicators.sma(10)
        sma_20 = self.indicators.sma(20)
        
        # Both should have same length
        self.assertEqual(len(sma_10), len(sma_20))
        
        # Test that moving averages are smoother than raw prices
        price_changes = self.sample_data['close'].diff().abs()
        sma_10_changes = sma_10.diff().abs()
        
        # Moving average should generally have smaller changes
        self.assertLess(sma_10_changes.dropna().mean(), price_changes.dropna().mean())


if __name__ == '__main__':
    unittest.main()