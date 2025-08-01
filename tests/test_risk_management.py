"""
Unit tests for RiskManager module
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
sys.path.append('/home/fiod/crypto')

from crypto_algo_trading.risk_management import RiskManager, RiskLevel, RiskParameters


class TestRiskParameters(unittest.TestCase):
    """Test cases for RiskParameters dataclass."""
    
    def test_default_parameters(self):
        """Test default risk parameters."""
        params = RiskParameters()
        
        self.assertEqual(params.max_portfolio_risk, 0.02)
        self.assertEqual(params.max_position_size, 0.1)
        self.assertEqual(params.max_correlation, 0.7)
        self.assertEqual(params.max_drawdown_limit, 0.15)
        self.assertEqual(params.stop_loss_atr_multiplier, 2.0)
        self.assertEqual(params.take_profit_ratio, 2.0)
        self.assertEqual(params.trailing_stop_activation, 0.1)
        self.assertEqual(params.volatility_lookback, 20)
        self.assertEqual(params.risk_free_rate, 0.02)
    
    def test_custom_parameters(self):
        """Test custom risk parameters."""
        params = RiskParameters(
            max_portfolio_risk=0.05,
            max_position_size=0.2,
            max_correlation=0.8
        )
        
        self.assertEqual(params.max_portfolio_risk, 0.05)
        self.assertEqual(params.max_position_size, 0.2)
        self.assertEqual(params.max_correlation, 0.8)
        # Other params should remain default
        self.assertEqual(params.max_drawdown_limit, 0.15)


class TestRiskManager(unittest.TestCase):
    """Test cases for RiskManager class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.initial_capital = 100000.0
        self.risk_manager = RiskManager(
            risk_level=RiskLevel.MODERATE,
            initial_capital=self.initial_capital
        )
        
        # Create sample OHLCV data
        dates = pd.date_range(start='2023-01-01', periods=50, freq='D')
        np.random.seed(42)
        
        base_price = 45000
        price_changes = np.random.normal(0, 1000, 50)
        prices = [base_price]
        for change in price_changes[1:]:
            new_price = max(prices[-1] + change, 1000)
            prices.append(new_price)
        
        self.sample_data = pd.DataFrame({
            'open': [p * (1 + np.random.uniform(-0.01, 0.01)) for p in prices],
            'high': [p * (1 + np.random.uniform(0, 0.02)) for p in prices],
            'low': [p * (1 + np.random.uniform(-0.02, 0)) for p in prices],
            'close': prices,
            'volume': [100 + np.random.randint(-20, 20) for _ in range(50)]
        }, index=dates)
        
        # Ensure OHLC relationships
        for i in range(len(self.sample_data)):
            row = self.sample_data.iloc[i]
            high = max(row['open'], row['high'], row['low'], row['close'])
            low = min(row['open'], row['high'], row['low'], row['close'])
            self.sample_data.iloc[i, self.sample_data.columns.get_loc('high')] = high
            self.sample_data.iloc[i, self.sample_data.columns.get_loc('low')] = low
    
    def test_init_moderate_risk(self):
        """Test RiskManager initialization with moderate risk."""
        self.assertEqual(self.risk_manager.risk_level, RiskLevel.MODERATE)
        self.assertEqual(self.risk_manager.initial_capital, self.initial_capital)
        self.assertEqual(self.risk_manager.current_capital, self.initial_capital)
        self.assertEqual(self.risk_manager.risk_multiplier, 1.0)
        self.assertFalse(self.risk_manager.emergency_stop)
    
    def test_init_conservative_risk(self):
        """Test RiskManager initialization with conservative risk."""
        conservative_rm = RiskManager(
            risk_level=RiskLevel.CONSERVATIVE,
            initial_capital=self.initial_capital
        )
        
        # Conservative should have lower risk parameters
        self.assertEqual(conservative_rm.params.max_portfolio_risk, 0.01)
        self.assertEqual(conservative_rm.params.max_position_size, 0.05)
        self.assertEqual(conservative_rm.params.max_drawdown_limit, 0.10)
    
    def test_init_aggressive_risk(self):
        """Test RiskManager initialization with aggressive risk."""
        aggressive_rm = RiskManager(
            risk_level=RiskLevel.AGGRESSIVE,
            initial_capital=self.initial_capital
        )
        
        # Aggressive should have higher risk parameters
        self.assertEqual(aggressive_rm.params.max_portfolio_risk, 0.03)
        self.assertEqual(aggressive_rm.params.max_position_size, 0.15)
        self.assertEqual(aggressive_rm.params.max_drawdown_limit, 0.20)
    
    def test_init_custom_params(self):
        """Test RiskManager initialization with custom parameters."""
        custom_params = RiskParameters(max_portfolio_risk=0.05)
        custom_rm = RiskManager(
            risk_level=RiskLevel.MODERATE,
            initial_capital=self.initial_capital,
            custom_params=custom_params
        )
        
        self.assertEqual(custom_rm.params.max_portfolio_risk, 0.05)
    
    def test_calculate_position_size(self):
        """Test position size calculation."""
        entry_price = 45000.0
        position_info = self.risk_manager.calculate_position_size(
            df=self.sample_data,
            entry_price=entry_price,
            signal_strength=1.0
        )
        
        # Check return structure
        self.assertIn('quantity', position_info)
        self.assertIn('position_value', position_info)
        self.assertIn('risk_amount', position_info)
        self.assertIn('stop_loss_price', position_info)
        self.assertIn('position_size_pct', position_info)
        
        # Check values are reasonable
        self.assertGreater(position_info['quantity'], 0)
        self.assertGreater(position_info['position_value'], 0)
        self.assertGreater(position_info['risk_amount'], 0)
        self.assertLess(position_info['stop_loss_price'], entry_price)
        self.assertLessEqual(position_info['position_size_pct'], self.risk_manager.params.max_position_size)
        
        # Check position value calculation
        expected_value = position_info['quantity'] * entry_price
        self.assertAlmostEqual(position_info['position_value'], expected_value, places=2)
    
    def test_calculate_position_size_with_custom_stop_loss(self):
        """Test position size calculation with custom stop loss."""
        entry_price = 45000.0
        stop_loss_price = 42000.0
        
        position_info = self.risk_manager.calculate_position_size(
            df=self.sample_data,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            signal_strength=1.0
        )
        
        self.assertEqual(position_info['stop_loss_price'], stop_loss_price)
        
        # Risk per share should be difference between entry and stop loss
        expected_risk_per_share = entry_price - stop_loss_price
        self.assertAlmostEqual(position_info['risk_per_share'], expected_risk_per_share, places=2)
    
    def test_calculate_position_size_signal_strength(self):
        """Test position size calculation with different signal strengths."""
        entry_price = 45000.0
        
        strong_signal = self.risk_manager.calculate_position_size(
            df=self.sample_data,
            entry_price=entry_price,
            signal_strength=1.0
        )
        
        weak_signal = self.risk_manager.calculate_position_size(
            df=self.sample_data,
            entry_price=entry_price,
            signal_strength=0.5
        )
        
        # Weak signal should result in smaller position or equal if at max limit
        self.assertLessEqual(weak_signal['quantity'], strong_signal['quantity'])
        self.assertLessEqual(weak_signal['risk_amount'], strong_signal['risk_amount'])
    
    def test_calculate_stop_loss_take_profit_long(self):
        """Test stop loss and take profit calculation for long position."""
        entry_price = 45000.0
        
        sl_tp = self.risk_manager.calculate_stop_loss_take_profit(
            df=self.sample_data,
            entry_price=entry_price,
            direction='long'
        )
        
        # Check structure
        self.assertIn('stop_loss', sl_tp)
        self.assertIn('take_profit', sl_tp)
        self.assertIn('risk_amount', sl_tp)
        self.assertIn('reward_amount', sl_tp)
        self.assertIn('risk_reward_ratio', sl_tp)
        self.assertIn('atr_value', sl_tp)
        
        # For long position
        self.assertLess(sl_tp['stop_loss'], entry_price)  # Stop loss below entry
        self.assertGreater(sl_tp['take_profit'], entry_price)  # Take profit above entry
        self.assertGreater(sl_tp['risk_reward_ratio'], 0)  # Positive risk/reward ratio
    
    def test_calculate_stop_loss_take_profit_short(self):
        """Test stop loss and take profit calculation for short position."""
        entry_price = 45000.0
        
        sl_tp = self.risk_manager.calculate_stop_loss_take_profit(
            df=self.sample_data,
            entry_price=entry_price,
            direction='short'
        )
        
        # For short position
        self.assertGreater(sl_tp['stop_loss'], entry_price)  # Stop loss above entry
        self.assertLess(sl_tp['take_profit'], entry_price)  # Take profit below entry
    
    def test_calculate_trailing_stop(self):
        """Test trailing stop calculation."""
        entry_price = 45000.0
        
        # Test with insufficient profit (should not activate)
        current_price = 45500.0  # 1.1% profit
        trailing_stop = self.risk_manager.calculate_trailing_stop(
            entry_price=entry_price,
            current_price=current_price,
            direction='long'
        )
        self.assertIsNone(trailing_stop)  # Should not activate
        
        # Test with sufficient profit (should activate)
        current_price = 50000.0  # 11.1% profit
        trailing_stop = self.risk_manager.calculate_trailing_stop(
            entry_price=entry_price,
            current_price=current_price,
            direction='long'
        )
        self.assertIsNotNone(trailing_stop)
        self.assertLess(trailing_stop, current_price)  # Should be below current price
        self.assertGreater(trailing_stop, entry_price)  # Should be above entry
    
    def test_calculate_trailing_stop_short(self):
        """Test trailing stop calculation for short position."""
        entry_price = 45000.0
        current_price = 40000.0  # 11.1% profit on short
        
        trailing_stop = self.risk_manager.calculate_trailing_stop(
            entry_price=entry_price,
            current_price=current_price,
            direction='short'
        )
        
        self.assertIsNotNone(trailing_stop)
        self.assertGreater(trailing_stop, current_price)  # Should be above current price
        self.assertLess(trailing_stop, entry_price)  # Should be below entry
    
    def test_check_portfolio_risk_basic(self):
        """Test basic portfolio risk checking."""
        new_position_risk = 1000.0
        symbol = "BTCUSDT"
        
        risk_check = self.risk_manager.check_portfolio_risk(
            new_position_risk=new_position_risk,
            symbol=symbol
        )
        
        # Check structure
        self.assertIn('approved', risk_check)
        self.assertIn('portfolio_risk_pct', risk_check)
        self.assertIn('portfolio_risk_ok', risk_check)
        self.assertIn('correlation_ok', risk_check)
        self.assertIn('emergency_stop', risk_check)
        
        # Should be approved for reasonable risk
        self.assertTrue(risk_check['approved'])
        self.assertTrue(risk_check['portfolio_risk_ok'])
        self.assertTrue(risk_check['correlation_ok'])
        self.assertFalse(risk_check['emergency_stop'])
    
    def test_check_portfolio_risk_excessive(self):
        """Test portfolio risk checking with excessive risk."""
        # Very large risk amount
        new_position_risk = 50000.0  # 50% of capital
        symbol = "BTCUSDT"
        
        risk_check = self.risk_manager.check_portfolio_risk(
            new_position_risk=new_position_risk,
            symbol=symbol
        )
        
        # Should be rejected due to excessive risk
        self.assertFalse(risk_check['approved'])
        self.assertFalse(risk_check['portfolio_risk_ok'])
    
    def test_check_portfolio_risk_correlation(self):
        """Test portfolio risk checking with correlation limits."""
        new_position_risk = 1000.0
        symbol = "BTCUSDT"
        correlations = {"ETHUSDT": 0.9}  # High correlation
        
        # Add existing position
        self.risk_manager.positions["ETHUSDT"] = {"risk_amount": 1000.0}
        
        risk_check = self.risk_manager.check_portfolio_risk(
            new_position_risk=new_position_risk,
            symbol=symbol,
            correlations=correlations
        )
        
        # Should be rejected due to high correlation
        self.assertFalse(risk_check['approved'])
        self.assertFalse(risk_check['correlation_ok'])
        self.assertGreaterEqual(risk_check['max_correlation'], 0.9)
    
    def test_update_portfolio_value(self):
        """Test portfolio value update and drawdown calculation."""
        timestamps = pd.date_range(start='2023-01-01', periods=5, freq='D')
        values = [100000, 95000, 90000, 95000, 100000]  # Drawdown and recovery
        
        for timestamp, value in zip(timestamps, values):
            self.risk_manager.update_portfolio_value(value, timestamp)
        
        # Check equity curve
        self.assertEqual(len(self.risk_manager.equity_curve), 5)
        self.assertEqual(self.risk_manager.current_capital, 100000)
        
        # Check drawdown calculation
        self.assertGreater(self.risk_manager.max_drawdown, 0)  # Should have recorded max drawdown
        self.assertEqual(self.risk_manager.current_drawdown, 0)  # Should be recovered
    
    def test_update_portfolio_value_emergency_stop(self):
        """Test emergency stop activation during large drawdown."""
        # First establish a baseline
        timestamp1 = pd.Timestamp('2023-01-01')
        self.risk_manager.update_portfolio_value(self.initial_capital, timestamp1)
        
        # Then simulate large drawdown (needs to exceed max_drawdown_limit * 1.5)
        # For moderate risk: 15% * 1.5 = 22.5%
        timestamp2 = pd.Timestamp('2023-01-02')
        large_drawdown_value = self.initial_capital * 0.75  # 25% drawdown
        self.risk_manager.update_portfolio_value(large_drawdown_value, timestamp2)
        
        # Should trigger emergency stop
        self.assertTrue(self.risk_manager.emergency_stop)
        self.assertLess(self.risk_manager.risk_multiplier, 1.0)
    
    def test_calculate_portfolio_volatility(self):
        """Test portfolio volatility calculation."""
        # Create sample returns data
        dates = pd.date_range(start='2023-01-01', periods=30, freq='D')
        np.random.seed(42)
        
        returns_data = {
            'BTCUSDT': pd.Series(np.random.normal(0.001, 0.02, 30), index=dates),
            'ETHUSDT': pd.Series(np.random.normal(0.0015, 0.025, 30), index=dates)
        }
        
        weights = {'BTCUSDT': 0.6, 'ETHUSDT': 0.4}
        
        portfolio_vol = self.risk_manager.calculate_portfolio_volatility(returns_data, weights)
        
        self.assertGreater(portfolio_vol, 0)
        self.assertIsInstance(portfolio_vol, float)
    
    def test_calculate_var_historical(self):
        """Test Value at Risk calculation using historical method."""
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 100), index=dates)
        
        var_95 = self.risk_manager.calculate_var(returns, confidence_level=0.05, method='historical')
        
        self.assertGreater(var_95, 0)  # VaR should be positive
        
        # Check that VaR is approximately the 5th percentile
        expected_var = -returns.quantile(0.05)
        self.assertAlmostEqual(var_95, expected_var, places=10)
    
    def test_calculate_expected_shortfall(self):
        """Test Expected Shortfall calculation."""
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 100), index=dates)
        
        es_95 = self.risk_manager.calculate_expected_shortfall(returns, confidence_level=0.05)
        
        self.assertGreater(es_95, 0)  # ES should be positive
        
        # ES should be greater than or equal to VaR
        var_95 = self.risk_manager.calculate_var(returns, confidence_level=0.05)
        self.assertGreaterEqual(es_95, var_95)
    
    def test_get_position_limits(self):
        """Test position limits retrieval."""
        symbol = "BTCUSDT"
        limits = self.risk_manager.get_position_limits(symbol)
        
        # Check structure
        self.assertIn('max_position_size_pct', limits)
        self.assertIn('max_position_value', limits)
        self.assertIn('max_risk_per_trade', limits)
        self.assertIn('current_risk_multiplier', limits)
        self.assertIn('emergency_stop_active', limits)
        
        # Check values
        self.assertEqual(limits['max_position_size_pct'], self.risk_manager.params.max_position_size)
        self.assertEqual(limits['max_position_value'], 
                        self.risk_manager.current_capital * self.risk_manager.params.max_position_size)
        self.assertEqual(limits['current_risk_multiplier'], self.risk_manager.risk_multiplier)
        self.assertEqual(limits['emergency_stop_active'], self.risk_manager.emergency_stop)
    
    def test_get_risk_metrics(self):
        """Test risk metrics retrieval."""
        # Add some portfolio history
        timestamp = pd.Timestamp('2023-01-01')
        self.risk_manager.update_portfolio_value(self.initial_capital, timestamp)
        
        metrics = self.risk_manager.get_risk_metrics()
        
        # Check structure
        self.assertIn('current_drawdown', metrics)
        self.assertIn('max_drawdown', metrics)
        self.assertIn('risk_multiplier', metrics)
        self.assertIn('emergency_stop', metrics)
        self.assertIn('portfolio_volatility', metrics)
        self.assertIn('current_capital', metrics)
        self.assertIn('total_return', metrics)
        self.assertIn('num_positions', metrics)
        
        # Check initial values
        self.assertEqual(metrics['current_capital'], self.initial_capital)
        self.assertEqual(metrics['total_return'], 0.0)
        self.assertEqual(metrics['num_positions'], 0)
    
    def test_reset(self):
        """Test risk manager reset functionality."""
        # Make some changes
        timestamp = pd.Timestamp('2023-01-01')
        self.risk_manager.update_portfolio_value(80000, timestamp)  # Create drawdown
        self.risk_manager.positions['BTCUSDT'] = {'risk_amount': 1000}
        
        # Reset
        self.risk_manager.reset()
        
        # Check reset state
        self.assertEqual(self.risk_manager.current_capital, self.initial_capital)
        self.assertEqual(len(self.risk_manager.positions), 0)
        self.assertTrue(self.risk_manager.equity_curve.empty)
        self.assertEqual(self.risk_manager.current_drawdown, 0.0)
        self.assertEqual(self.risk_manager.max_drawdown, 0.0)
        self.assertEqual(self.risk_manager.risk_multiplier, 1.0)
        self.assertFalse(self.risk_manager.emergency_stop)
    
    def test_edge_cases(self):
        """Test edge cases and error conditions."""
        # Zero risk per share
        entry_price = 45000.0
        stop_loss_price = 45000.0  # Same as entry
        
        position_info = self.risk_manager.calculate_position_size(
            df=self.sample_data,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price
        )
        
        # Should return zero quantity
        self.assertEqual(position_info['quantity'], 0)
        self.assertEqual(position_info['position_value'], 0)
        self.assertEqual(position_info['risk_amount'], 0)
    
    def test_empty_data_handling(self):
        """Test handling of empty data."""
        empty_data = pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
        
        # Should raise ValueError for empty DataFrame when creating TechnicalIndicators
        with self.assertRaises(ValueError):
            position_info = self.risk_manager.calculate_position_size(
                df=empty_data,
                entry_price=45000.0
            )


if __name__ == '__main__':
    unittest.main()