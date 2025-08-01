"""
Unit tests for PerformanceAnalyzer module
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
sys.path.append('/home/fiod/crypto')

from crypto_algo_trading.performance import PerformanceAnalyzer, PerformanceMetrics


class TestPerformanceAnalyzer(unittest.TestCase):
    """Test cases for PerformanceAnalyzer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.analyzer = PerformanceAnalyzer(
            risk_free_rate=0.02,
            benchmark_symbol='BTC'
        )
        
        # Create sample returns data
        dates = pd.date_range(start='2023-01-01', periods=252, freq='D')  # One year of daily data
        np.random.seed(42)
        
        # Generate returns with some realistic characteristics
        trend = np.linspace(0, 0.1, 252) / 252  # 10% annual trend
        volatility = np.random.normal(0, 0.02, 252)  # 2% daily volatility
        self.sample_returns = pd.Series(trend + volatility, index=dates)
        
        # Create equity curve from returns
        initial_value = 100000
        equity_values = [initial_value]
        for ret in self.sample_returns:
            new_value = equity_values[-1] * (1 + ret)
            equity_values.append(new_value)
        
        self.equity_curve = pd.Series(equity_values[1:], index=dates)
        
        # Create sample benchmark returns
        benchmark_trend = np.linspace(0, 0.08, 252) / 252  # 8% annual benchmark trend
        benchmark_volatility = np.random.normal(0, 0.015, 252)  # 1.5% daily volatility
        self.benchmark_returns = pd.Series(benchmark_trend + benchmark_volatility, index=dates)
        
        # Create sample trade history
        trade_dates = pd.date_range(start='2023-01-01', periods=20, freq='10D')
        self.trade_history = pd.DataFrame({
            'symbol': ['BTCUSDT'] * 20,
            'side': ['buy', 'sell'] * 10,
            'quantity': [1.0] * 20,
            'price': 45000 + np.random.normal(0, 2000, 20),
            'commission': [45.0] * 20,
            'slippage': [22.5] * 20,
            'strategy': ['Test Strategy'] * 20
        }, index=trade_dates)
    
    def test_init(self):
        """Test PerformanceAnalyzer initialization."""
        self.assertEqual(self.analyzer.risk_free_rate, 0.02)
        self.assertEqual(self.analyzer.benchmark_symbol, 'BTC')
    
    def test_calculate_returns_metrics_basic(self):
        """Test basic returns metrics calculation."""
        metrics = self.analyzer.calculate_returns_metrics(self.sample_returns)
        
        # Check that all expected metrics are present
        expected_metrics = [
            'total_return', 'annualized_return', 'annualized_volatility',
            'sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'max_drawdown',
            'var_95', 'expected_shortfall', 'skewness', 'kurtosis',
            'periods_analyzed', 'periods_per_year'
        ]
        
        for metric in expected_metrics:
            self.assertIn(metric, metrics)
        
        # Check metric types and ranges
        self.assertIsInstance(metrics['total_return'], (float, np.floating))
        self.assertIsInstance(metrics['sharpe_ratio'], (float, np.floating))
        self.assertLessEqual(metrics['max_drawdown'], 0)  # Max drawdown should be negative or zero
        self.assertGreater(metrics['var_95'], 0)  # VaR should be positive
        self.assertGreaterEqual(metrics['expected_shortfall'], metrics['var_95'])  # ES >= VaR
        self.assertEqual(metrics['periods_analyzed'], len(self.sample_returns))
    
    def test_calculate_returns_metrics_with_benchmark(self):
        """Test returns metrics calculation with benchmark."""
        metrics = self.analyzer.calculate_returns_metrics(
            self.sample_returns, 
            self.benchmark_returns
        )
        
        # Should include benchmark-related metrics
        benchmark_metrics = ['beta', 'alpha', 'correlation', 'information_ratio']
        for metric in benchmark_metrics:
            self.assertIn(metric, metrics)
        
        # Check that beta and correlation are reasonable
        if not np.isnan(metrics['beta']):
            self.assertGreater(metrics['beta'], -2)  # Beta shouldn't be extremely negative
            self.assertLess(metrics['beta'], 5)  # Beta shouldn't be extremely positive
        
        if not np.isnan(metrics['correlation']):
            self.assertGreaterEqual(metrics['correlation'], -1)
            self.assertLessEqual(metrics['correlation'], 1)
    
    def test_calculate_returns_metrics_empty(self):
        """Test returns metrics with empty data."""
        empty_returns = pd.Series(dtype=float)
        metrics = self.analyzer.calculate_returns_metrics(empty_returns)
        
        self.assertEqual(metrics, {})
    
    def test_analyze_drawdowns(self):
        """Test drawdown analysis."""
        drawdown_analysis = self.analyzer.analyze_drawdowns(self.equity_curve)
        
        # Check structure
        expected_keys = [
            'drawdown_periods', 'total_drawdown_periods', 'avg_drawdown',
            'max_drawdown', 'avg_duration_days', 'max_duration_days',
            'avg_recovery_days', 'recovery_rate', 'current_drawdown',
            'time_in_drawdown'
        ]
        
        for key in expected_keys:
            self.assertIn(key, drawdown_analysis)
        
        # Check data types and ranges
        self.assertIsInstance(drawdown_analysis['drawdown_periods'], list)
        self.assertIsInstance(drawdown_analysis['total_drawdown_periods'], int)
        self.assertLessEqual(drawdown_analysis['max_drawdown'], 0)
        self.assertGreaterEqual(drawdown_analysis['avg_duration_days'], 0)
        self.assertGreaterEqual(drawdown_analysis['recovery_rate'], 0)
        self.assertLessEqual(drawdown_analysis['recovery_rate'], 1)
        self.assertGreaterEqual(drawdown_analysis['time_in_drawdown'], 0)
        self.assertLessEqual(drawdown_analysis['time_in_drawdown'], 100)
    
    def test_analyze_drawdowns_empty(self):
        """Test drawdown analysis with empty data."""
        empty_curve = pd.Series(dtype=float)
        analysis = self.analyzer.analyze_drawdowns(empty_curve)
        
        self.assertEqual(analysis, {})
    
    def test_analyze_drawdowns_no_drawdowns(self):
        """Test drawdown analysis with no drawdowns (only increasing equity)."""
        dates = pd.date_range(start='2023-01-01', periods=10, freq='D')
        increasing_curve = pd.Series([100000 + i*1000 for i in range(10)], index=dates)
        
        analysis = self.analyzer.analyze_drawdowns(increasing_curve)
        
        self.assertEqual(analysis['total_drawdown_periods'], 0)
        self.assertEqual(analysis['max_drawdown'], 0)
        self.assertEqual(analysis['recovery_rate'], 1)  # No drawdowns means 100% recovery rate
    
    def test_analyze_trades(self):
        """Test trade analysis."""
        trade_analysis = self.analyzer.analyze_trades(self.trade_history)
        
        # Check structure
        expected_keys = [
            'total_trades', 'winning_trades', 'losing_trades', 'win_rate',
            'avg_win', 'avg_loss', 'largest_win', 'largest_loss',
            'profit_factor', 'gross_profit', 'gross_loss',
            'avg_holding_period_days', 'max_consecutive_wins',
            'max_consecutive_losses', 'monthly_pnl', 'trade_details'
        ]
        
        for key in expected_keys:
            self.assertIn(key, trade_analysis)
        
        # Check data types and ranges
        self.assertIsInstance(trade_analysis['total_trades'], int)
        self.assertGreaterEqual(trade_analysis['win_rate'], 0)
        self.assertLessEqual(trade_analysis['win_rate'], 1)
        self.assertGreaterEqual(trade_analysis['profit_factor'], 0)
        self.assertIsInstance(trade_analysis['trade_details'], pd.DataFrame)
        self.assertIsInstance(trade_analysis['monthly_pnl'], dict)
    
    def test_analyze_trades_empty(self):
        """Test trade analysis with empty data."""
        empty_trades = pd.DataFrame()
        analysis = self.analyzer.analyze_trades(empty_trades)
        
        self.assertEqual(analysis, {})
    
    def test_analyze_trades_no_closed_trades(self):
        """Test trade analysis with only buy trades (no closed positions)."""
        buy_only_trades = self.trade_history[self.trade_history['side'] == 'buy'].copy()
        analysis = self.analyzer.analyze_trades(buy_only_trades)
        
        # Should handle gracefully
        self.assertIn('total_trades', analysis)
        if analysis['total_trades'] == 0:
            # If no round-trip trades found
            self.assertEqual(analysis['total_trades'], 0)
    
    def test_calculate_consecutive_runs(self):
        """Test consecutive runs calculation."""
        # Test with alternating pattern
        alternating = pd.Series([True, False, True, False, True])
        max_run = self.analyzer._calculate_consecutive_runs(alternating)
        self.assertEqual(max_run, 1)
        
        # Test with consecutive trues
        consecutive = pd.Series([True, True, True, False, True, True])
        max_run = self.analyzer._calculate_consecutive_runs(consecutive)
        self.assertEqual(max_run, 3)
        
        # Test with no trues
        no_trues = pd.Series([False, False, False])
        max_run = self.analyzer._calculate_consecutive_runs(no_trues)
        self.assertEqual(max_run, 0)
        
        # Test with empty series
        empty_series = pd.Series(dtype=bool)
        max_run = self.analyzer._calculate_consecutive_runs(empty_series)
        self.assertEqual(max_run, 0)
    
    def test_calculate_rolling_metrics(self):
        """Test rolling metrics calculation."""
        rolling_metrics = self.analyzer.calculate_rolling_metrics(self.sample_returns, window=60)
        
        # Check structure
        expected_columns = [
            'rolling_return', 'rolling_volatility', 'rolling_sharpe', 'rolling_max_dd'
        ]
        
        for col in expected_columns:
            self.assertIn(col, rolling_metrics.columns)
        
        # Check that results are reasonable
        self.assertGreater(len(rolling_metrics), 0)
        self.assertTrue(rolling_metrics['rolling_volatility'].dropna().gt(0).all())
    
    def test_calculate_rolling_metrics_insufficient_data(self):
        """Test rolling metrics with insufficient data."""
        short_returns = self.sample_returns.head(30)  # Less than window size
        rolling_metrics = self.analyzer.calculate_rolling_metrics(short_returns, window=60)
        
        # Should return empty DataFrame
        self.assertTrue(rolling_metrics.empty)
    
    def test_compare_strategies(self):
        """Test strategy comparison."""
        # Create mock strategy results
        strategy_results = {
            'Strategy A': {
                'performance_metrics': {
                    'total_return': 0.15,
                    'sharpe_ratio': 1.2,
                    'max_drawdown': -0.08
                }
            },
            'Strategy B': {
                'performance_metrics': {
                    'total_return': 0.12,
                    'sharpe_ratio': 1.5,
                    'max_drawdown': -0.05
                }
            }
        }
        
        comparison_df = self.analyzer.compare_strategies(strategy_results)
        
        # Check structure
        self.assertIsInstance(comparison_df, pd.DataFrame)
        self.assertEqual(len(comparison_df), 2)
        self.assertIn('total_return', comparison_df.columns)
        self.assertIn('sharpe_ratio', comparison_df.columns)
        self.assertIn('max_drawdown', comparison_df.columns)
        
        # Check that strategies are sorted by Sharpe ratio (descending)
        if 'sharpe_rank' in comparison_df.columns:
            self.assertEqual(comparison_df.index[0], 'Strategy B')  # Higher Sharpe ratio
    
    def test_compare_strategies_empty(self):
        """Test strategy comparison with empty results."""
        empty_results = {}
        comparison_df = self.analyzer.compare_strategies(empty_results)
        
        self.assertTrue(comparison_df.empty)
    
    def test_infer_frequency(self):
        """Test frequency inference."""
        # Daily data
        daily_series = pd.Series([1, 2, 3], index=pd.date_range('2023-01-01', periods=3, freq='D'))
        daily_freq = self.analyzer._infer_frequency(daily_series)
        self.assertEqual(daily_freq, 252)  # Business days per year
        
        # Weekly data
        weekly_series = pd.Series([1, 2, 3], index=pd.date_range('2023-01-01', periods=3, freq='W'))
        weekly_freq = self.analyzer._infer_frequency(weekly_series)
        self.assertEqual(weekly_freq, 52)
        
        # Monthly data
        monthly_series = pd.Series([1, 2, 3], index=pd.date_range('2023-01-01', periods=3, freq='M'))
        monthly_freq = self.analyzer._infer_frequency(monthly_series)
        self.assertEqual(monthly_freq, 12)
        
        # Single value series
        single_series = pd.Series([1], index=[pd.Timestamp('2023-01-01')])
        single_freq = self.analyzer._infer_frequency(single_series)
        self.assertEqual(single_freq, 252)  # Default to daily
    
    def test_generate_performance_report(self):
        """Test comprehensive performance report generation."""
        # Create mock backtest results
        backtest_results = {
            'equity_curve': self.equity_curve,
            'trade_history': self.trade_history,
            'strategy_name': 'Test Strategy'
        }
        
        # Create benchmark data
        benchmark_data = pd.DataFrame({
            'close': self.equity_curve * 0.8  # Benchmark performs 20% worse
        })
        
        report = self.analyzer.generate_performance_report(backtest_results, benchmark_data)
        
        # Check structure
        expected_sections = ['returns_metrics', 'drawdown_analysis', 'trade_analysis', 'strategy_info']
        for section in expected_sections:
            self.assertIn(section, report)
        
        # Check returns metrics
        self.assertIn('total_return', report['returns_metrics'])
        self.assertIn('sharpe_ratio', report['returns_metrics'])
        
        # Check drawdown analysis
        self.assertIn('max_drawdown', report['drawdown_analysis'])
        self.assertIn('total_drawdown_periods', report['drawdown_analysis'])
        
        # Check trade analysis
        self.assertIn('total_trades', report['trade_analysis'])
        self.assertIn('win_rate', report['trade_analysis'])
        
        # Check strategy info
        self.assertIn('strategy_name', report['strategy_info'])
        self.assertEqual(report['strategy_info']['strategy_name'], 'Test Strategy')
    
    def test_generate_performance_report_minimal(self):
        """Test performance report with minimal data."""
        minimal_results = {
            'equity_curve': pd.Series(dtype=float),
            'trade_history': pd.DataFrame(),
            'strategy_name': 'Minimal Strategy'
        }
        
        report = self.analyzer.generate_performance_report(minimal_results)
        
        # Should handle gracefully
        self.assertIsInstance(report, dict)
        self.assertIn('strategy_info', report)
    
    def test_performance_metrics_dataclass(self):
        """Test PerformanceMetrics dataclass."""
        metrics = PerformanceMetrics(
            total_return=0.15,
            annualized_return=0.12,
            volatility=0.18,
            sharpe_ratio=1.2,
            sortino_ratio=1.5,
            calmar_ratio=0.8,
            max_drawdown=-0.08,
            var_95=0.025,
            expected_shortfall=0.035,
            skewness=-0.2,
            kurtosis=0.5,
            win_rate=0.55,
            profit_factor=1.8,
            avg_win=0.02,
            avg_loss=-0.015,
            total_trades=50
        )
        
        self.assertEqual(metrics.total_return, 0.15)
        self.assertEqual(metrics.sharpe_ratio, 1.2)
        self.assertEqual(metrics.total_trades, 50)
    
    def test_edge_cases(self):
        """Test various edge cases."""
        # All zero returns
        zero_returns = pd.Series([0.0] * 100, index=pd.date_range('2023-01-01', periods=100, freq='D'))
        metrics = self.analyzer.calculate_returns_metrics(zero_returns)
        
        self.assertEqual(metrics['total_return'], 0.0)
        self.assertEqual(metrics['annualized_volatility'], 0.0)
        self.assertEqual(metrics['sharpe_ratio'], 0.0)
        
        # All positive returns (no drawdown)
        positive_returns = pd.Series([0.01] * 100, index=pd.date_range('2023-01-01', periods=100, freq='D'))
        positive_metrics = self.analyzer.calculate_returns_metrics(positive_returns)
        
        self.assertGreater(positive_metrics['total_return'], 0)
        # Sortino ratio should be very high (infinite) since no negative returns
        self.assertGreater(positive_metrics['sortino_ratio'], 10)  # Should be very high
        
        # Very volatile returns
        volatile_returns = pd.Series(
            np.random.normal(0, 0.1, 100), 
            index=pd.date_range('2023-01-01', periods=100, freq='D')
        )
        volatile_metrics = self.analyzer.calculate_returns_metrics(volatile_returns)
        
        self.assertGreater(volatile_metrics['annualized_volatility'], 0.5)  # Should be very volatile


if __name__ == '__main__':
    unittest.main()