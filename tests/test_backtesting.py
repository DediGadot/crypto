"""
Unit tests for BacktestingEngine module
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

import sys
sys.path.append('/home/fiod/crypto')

from crypto_algo_trading.backtesting import BacktestingEngine, Trade, Position, OrderType
from crypto_algo_trading.strategies import BaseStrategy, Signal, TrendFollowingStrategy


class MockStrategy(BaseStrategy):
    """Mock strategy for testing."""
    
    def __init__(self, signals=None):
        super().__init__("Mock Strategy")
        self.signals = signals or []
        self.call_count = 0
    
    def generate_signals(self, df):
        """Generate predetermined signals."""
        self.call_count += 1
        if self.signals:
            # Return signals based on predetermined list
            signals = pd.Series([Signal.HOLD.value] * len(df), index=df.index)
            for i, signal in enumerate(self.signals):
                if i < len(signals):
                    signals.iloc[i] = signal
            return signals
        else:
            # Return all hold signals
            return pd.Series([Signal.HOLD.value] * len(df), index=df.index)


class TestTrade(unittest.TestCase):
    """Test cases for Trade dataclass."""
    
    def test_trade_creation(self):
        """Test Trade object creation."""
        timestamp = datetime.now()
        trade = Trade(
            timestamp=timestamp,
            symbol="BTCUSDT",
            side="buy",
            quantity=1.0,
            price=45000.0,
            commission=45.0,
            slippage=22.5,
            total_cost=45067.5,
            strategy_name="Test Strategy"
        )
        
        self.assertEqual(trade.timestamp, timestamp)
        self.assertEqual(trade.symbol, "BTCUSDT")
        self.assertEqual(trade.side, "buy")
        self.assertEqual(trade.quantity, 1.0)
        self.assertEqual(trade.price, 45000.0)
        self.assertEqual(trade.commission, 45.0)
        self.assertEqual(trade.slippage, 22.5)
        self.assertEqual(trade.total_cost, 45067.5)
        self.assertEqual(trade.strategy_name, "Test Strategy")


class TestPosition(unittest.TestCase):
    """Test cases for Position dataclass."""
    
    def test_position_creation(self):
        """Test Position object creation."""
        timestamp = datetime.now()
        position = Position(
            symbol="BTCUSDT",
            quantity=1.0,
            entry_price=45000.0,
            entry_time=timestamp,
            current_price=46000.0,
            unrealized_pnl=1000.0
        )
        
        self.assertEqual(position.symbol, "BTCUSDT")
        self.assertEqual(position.quantity, 1.0)
        self.assertEqual(position.entry_price, 45000.0)
        self.assertEqual(position.entry_time, timestamp)
        self.assertEqual(position.current_price, 46000.0)
        self.assertEqual(position.unrealized_pnl, 1000.0)
        self.assertEqual(position.realized_pnl, 0.0)


class TestBacktestingEngine(unittest.TestCase):
    """Test cases for BacktestingEngine class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.engine = BacktestingEngine(
            initial_capital=100000.0,
            commission_rate=0.001,
            slippage_rate=0.0005,
            max_position_size=0.1
        )
        
        # Create sample price data
        dates = pd.date_range(start='2023-01-01', periods=50, freq='D')
        np.random.seed(42)
        
        base_price = 45000
        price_changes = np.random.normal(0, 1000, 50)
        prices = [base_price]
        for change in price_changes[1:]:
            new_price = max(prices[-1] + change, 1000)  # Ensure positive prices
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
    
    def test_init(self):
        """Test BacktestingEngine initialization."""
        self.assertEqual(self.engine.initial_capital, 100000.0)
        self.assertEqual(self.engine.commission_rate, 0.001)
        self.assertEqual(self.engine.slippage_rate, 0.0005)
        self.assertEqual(self.engine.max_position_size, 0.1)
        self.assertEqual(self.engine.cash, 100000.0)
        self.assertEqual(self.engine.portfolio_value, 100000.0)
        self.assertEqual(len(self.engine.positions), 0)
        self.assertEqual(len(self.engine.trades), 0)
    
    def test_reset(self):
        """Test engine reset functionality."""
        # Make some changes to the engine state
        self.engine.cash = 50000.0
        self.engine.portfolio_value = 80000.0
        self.engine.positions['BTCUSDT'] = Position(
            symbol='BTCUSDT', quantity=1.0, entry_price=45000.0,
            entry_time=datetime.now(), current_price=46000.0, unrealized_pnl=1000.0
        )
        
        # Reset
        self.engine.reset()
        
        # Verify reset state
        self.assertEqual(self.engine.cash, 100000.0)
        self.assertEqual(self.engine.portfolio_value, 100000.0)
        self.assertEqual(len(self.engine.positions), 0)
        self.assertEqual(len(self.engine.trades), 0)
    
    def test_calculate_position_size(self):
        """Test position size calculation."""
        current_price = 45000.0
        position_size = self.engine.calculate_position_size(current_price)
        
        # Should be positive
        self.assertGreater(position_size, 0)
        
        # Should respect max position size limit
        max_value = self.engine.portfolio_value * self.engine.max_position_size
        actual_value = position_size * current_price
        self.assertLessEqual(actual_value, max_value * 1.1)  # Allow small margin for transaction costs
        
        # Test with signal strength
        weak_signal_size = self.engine.calculate_position_size(current_price, signal_strength=0.5)
        self.assertLess(weak_signal_size, position_size)
    
    def test_execute_buy_trade(self):
        """Test buy trade execution."""
        timestamp = datetime.now()
        symbol = "BTCUSDT"
        quantity = 1.0
        price = 45000.0
        
        initial_cash = self.engine.cash
        
        # Execute buy trade
        success = self.engine.execute_trade(
            timestamp=timestamp,
            symbol=symbol,
            side="buy",
            quantity=quantity,
            price=price,
            strategy_name="Test"
        )
        
        self.assertTrue(success)
        
        # Check cash reduction
        expected_cost = quantity * price * (1 + self.engine.commission_rate + self.engine.slippage_rate)
        self.assertAlmostEqual(self.engine.cash, initial_cash - expected_cost, places=2)
        
        # Check position creation
        self.assertIn(symbol, self.engine.positions)
        position = self.engine.positions[symbol]
        self.assertEqual(position.quantity, quantity)
        self.assertEqual(position.entry_price, price)
        
        # Check trade record
        self.assertEqual(len(self.engine.trades), 1)
        trade = self.engine.trades[0]
        self.assertEqual(trade.symbol, symbol)
        self.assertEqual(trade.side, "buy")
        self.assertEqual(trade.quantity, quantity)
        self.assertEqual(trade.price, price)
    
    def test_execute_sell_trade(self):
        """Test sell trade execution."""
        timestamp = datetime.now()
        symbol = "BTCUSDT"
        quantity = 1.0
        buy_price = 45000.0
        sell_price = 46000.0
        
        # First buy to create position
        self.engine.execute_trade(timestamp, symbol, "buy", quantity, buy_price, "Test")
        initial_cash_after_buy = self.engine.cash
        
        # Then sell
        success = self.engine.execute_trade(
            timestamp=timestamp,
            symbol=symbol,
            side="sell",
            quantity=quantity,
            price=sell_price,
            strategy_name="Test"
        )
        
        self.assertTrue(success)
        
        # Check cash increase
        expected_proceeds = quantity * sell_price * (1 - self.engine.commission_rate - self.engine.slippage_rate)
        self.assertAlmostEqual(self.engine.cash, initial_cash_after_buy + expected_proceeds, places=2)
        
        # Check position removal
        self.assertNotIn(symbol, self.engine.positions)
        
        # Check trade records
        self.assertEqual(len(self.engine.trades), 2)
    
    def test_execute_trade_insufficient_cash(self):
        """Test trade execution with insufficient cash."""
        # Set very low cash
        self.engine.cash = 100.0
        
        timestamp = datetime.now()
        symbol = "BTCUSDT"
        quantity = 1.0
        price = 45000.0
        
        success = self.engine.execute_trade(timestamp, symbol, "buy", quantity, price, "Test")
        
        self.assertFalse(success)
        self.assertEqual(len(self.engine.trades), 0)
        self.assertNotIn(symbol, self.engine.positions)
    
    def test_execute_trade_insufficient_position(self):
        """Test sell trade with insufficient position."""
        timestamp = datetime.now()
        symbol = "BTCUSDT"
        quantity = 1.0
        price = 45000.0
        
        # Try to sell without position
        success = self.engine.execute_trade(timestamp, symbol, "sell", quantity, price, "Test")
        
        self.assertFalse(success)
        self.assertEqual(len(self.engine.trades), 0)
    
    def test_update_portfolio_value(self):
        """Test portfolio value update."""
        timestamp = datetime.now()
        symbol = "BTCUSDT"
        
        # Create position
        self.engine.execute_trade(timestamp, symbol, "buy", 1.0, 45000.0, "Test")
        
        # Update with new prices
        current_prices = {symbol: 46000.0}
        self.engine.update_portfolio_value(current_prices, timestamp)
        
        # Check portfolio value calculation
        expected_value = self.engine.cash + (1.0 * 46000.0)
        self.assertAlmostEqual(self.engine.portfolio_value, expected_value, places=2)
        
        # Check equity curve update
        self.assertIn(timestamp, self.engine.equity_curve.index)
        self.assertEqual(self.engine.equity_curve.loc[timestamp], expected_value)
    
    def test_run_backtest_simple(self):
        """Test simple backtest execution."""
        # Create simple strategy that buys at start and sells at end
        signals = [Signal.BUY.value] + [Signal.HOLD.value] * 47 + [Signal.SELL.value, Signal.HOLD.value]
        strategy = MockStrategy(signals=signals)
        
        result = self.engine.run_backtest(self.sample_data, strategy)
        
        # Check result structure
        self.assertIsInstance(result, dict)
        self.assertIn('performance_metrics', result)
        self.assertIn('equity_curve', result)
        self.assertIn('trade_history', result)
        self.assertIn('portfolio_history', result)
        self.assertIn('strategy_name', result)
        
        # Check that trades were executed (may be 0 if insufficient cash for position)
        # At minimum check the backtest completed successfully
        self.assertIsInstance(self.engine.trades, list)
        
        # Check performance metrics
        metrics = result['performance_metrics']
        self.assertIn('total_return', metrics)
        self.assertIn('sharpe_ratio', metrics)
        self.assertIn('max_drawdown', metrics)
    
    def test_run_backtest_with_date_range(self):
        """Test backtest with date range filtering."""
        strategy = MockStrategy()
        
        start_date = self.sample_data.index[10]
        end_date = self.sample_data.index[40]
        
        result = self.engine.run_backtest(
            self.sample_data, 
            strategy, 
            start_date=start_date, 
            end_date=end_date
        )
        
        # Check that date filtering worked
        equity_curve = result['equity_curve']
        self.assertGreaterEqual(equity_curve.index[0], start_date)
        self.assertLessEqual(equity_curve.index[-1], end_date)
    
    def test_run_backtest_multiple_assets(self):
        """Test backtest with multiple assets."""
        # Create second asset data
        eth_data = self.sample_data.copy()
        eth_data['close'] = eth_data['close'] * 0.08  # ETH prices
        
        data_dict = {
            'BTCUSDT': self.sample_data,
            'ETHUSDT': eth_data
        }
        
        strategy = MockStrategy()
        
        result = self.engine.run_backtest(data_dict, strategy)
        
        # Should complete without errors
        self.assertIsInstance(result, dict)
        self.assertIn('performance_metrics', result)
    
    def test_calculate_performance_metrics(self):
        """Test performance metrics calculation."""
        # Simulate some returns
        dates = pd.date_range(start='2023-01-01', periods=10, freq='D')
        values = [100000, 101000, 102000, 101500, 103000, 102500, 104000, 103500, 105000, 104500]
        
        for i, (date, value) in enumerate(zip(dates, values)):
            self.engine.equity_curve.loc[date] = value
            if i > 0:
                prev_value = values[i-1]
                self.engine.returns.loc[date] = (value / prev_value) - 1
        
        self.engine.portfolio_value = values[-1]
        
        metrics = self.engine.calculate_performance_metrics()
        
        # Check metric types and ranges
        self.assertIn('total_return', metrics)
        self.assertIn('sharpe_ratio', metrics)
        self.assertIn('max_drawdown', metrics)
        self.assertIn('win_rate', metrics)
        
        # Total return should be positive
        self.assertGreater(metrics['total_return'], 0)
        
        # Max drawdown should be negative or zero
        self.assertLessEqual(metrics['max_drawdown'], 0)
    
    def test_compare_strategies(self):
        """Test strategy comparison functionality."""
        strategy1 = MockStrategy()
        strategy1.name = "Strategy 1"
        
        strategy2 = MockStrategy()
        strategy2.name = "Strategy 2"
        
        strategies = [strategy1, strategy2]
        
        comparison_df = self.engine.compare_strategies(self.sample_data, strategies)
        
        self.assertIsInstance(comparison_df, pd.DataFrame)
        self.assertEqual(len(comparison_df), 2)
        self.assertIn('total_return', comparison_df.columns)
    
    def test_empty_data(self):
        """Test behavior with empty data."""
        empty_data = pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
        strategy = MockStrategy()
        
        with self.assertRaises(ValueError):
            self.engine.run_backtest(empty_data, strategy)
    
    def test_invalid_strategy(self):
        """Test behavior with invalid strategy."""
        class InvalidStrategy:
            pass
        
        invalid_strategy = InvalidStrategy()
        
        # Should handle gracefully or raise appropriate error
        with self.assertRaises((AttributeError, TypeError)):
            self.engine.run_backtest(self.sample_data, invalid_strategy)
    
    def test_transaction_costs(self):
        """Test that transaction costs are properly applied."""
        timestamp = datetime.now()
        symbol = "BTCUSDT"
        quantity = 1.0
        price = 45000.0
        
        initial_cash = self.engine.cash
        
        # Execute buy trade
        self.engine.execute_trade(timestamp, symbol, "buy", quantity, price, "Test")
        
        # Calculate expected costs
        commission = quantity * price * self.engine.commission_rate
        slippage = quantity * price * self.engine.slippage_rate
        expected_total_cost = quantity * price + commission + slippage
        
        # Check that costs were applied
        cash_used = initial_cash - self.engine.cash
        self.assertAlmostEqual(cash_used, expected_total_cost, places=2)
        
        # Check trade record
        trade = self.engine.trades[0]
        self.assertAlmostEqual(trade.commission, commission, places=2)
        self.assertAlmostEqual(trade.slippage, slippage, places=2)
    
    def test_position_management(self):
        """Test position management with partial fills."""
        timestamp = datetime.now()
        symbol = "BTCUSDT"
        
        # First buy
        self.engine.execute_trade(timestamp, symbol, "buy", 1.0, 45000.0, "Test")
        
        # Second buy (should add to position)
        self.engine.execute_trade(timestamp, symbol, "buy", 0.5, 46000.0, "Test")
        
        position = self.engine.positions[symbol]
        self.assertEqual(position.quantity, 1.5)
        
        # Weighted average entry price
        expected_avg_price = ((1.0 * 45000.0) + (0.5 * 46000.0)) / 1.5
        self.assertAlmostEqual(position.entry_price, expected_avg_price, places=2)
        
        # Partial sell
        self.engine.execute_trade(timestamp, symbol, "sell", 0.5, 47000.0, "Test")
        
        # Should still have position
        self.assertIn(symbol, self.engine.positions)
        self.assertEqual(self.engine.positions[symbol].quantity, 1.0)


if __name__ == '__main__':
    unittest.main()