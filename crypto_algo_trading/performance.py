"""
Performance Analysis Module for Crypto Algorithmic Trading

This module provides comprehensive performance analysis and reporting functionality
including risk-adjusted returns, drawdown analysis, trade analysis, and benchmarking.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
import warnings
import logging

# Optional plotting imports
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    warnings.warn("Matplotlib/Seaborn not available. Plotting functions will not work.")

logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Container for performance metrics."""
    total_return: float
    annualized_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    var_95: float
    expected_shortfall: float
    skewness: float
    kurtosis: float
    win_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    total_trades: int


class PerformanceAnalyzer:
    """
    Comprehensive performance analysis for cryptocurrency trading strategies.
    
    Provides detailed analysis of returns, risk metrics, drawdowns, trade statistics,
    and comparison with benchmarks.
    """
    
    def __init__(self, 
                 risk_free_rate: float = 0.02,
                 benchmark_symbol: str = 'BTC'):
        """
        Initialize Performance Analyzer.
        
        Args:
            risk_free_rate: Annual risk-free rate for Sharpe ratio calculation
            benchmark_symbol: Benchmark symbol for comparison
        """
        self.risk_free_rate = risk_free_rate
        self.benchmark_symbol = benchmark_symbol
        
    def calculate_returns_metrics(self, 
                                returns: pd.Series,
                                benchmark_returns: Optional[pd.Series] = None) -> Dict[str, float]:
        """
        Calculate comprehensive return-based performance metrics.
        
        Args:
            returns: Series of period returns
            benchmark_returns: Optional benchmark returns for comparison
            
        Returns:
            Dictionary with performance metrics
        """
        if returns.empty:
            return {}
        
        # Basic return metrics
        total_return = (1 + returns).prod() - 1
        mean_return = returns.mean()
        
        # Annualized metrics (assuming daily returns)
        periods_per_year = self._infer_frequency(returns)
        annualized_return = (1 + mean_return) ** periods_per_year - 1
        annualized_volatility = returns.std() * np.sqrt(periods_per_year)
        
        # Risk-adjusted metrics
        excess_returns = returns - (self.risk_free_rate / periods_per_year)
        
        # Sharpe ratio
        if returns.std() != 0:
            sharpe_ratio = excess_returns.mean() / returns.std() * np.sqrt(periods_per_year)
        else:
            sharpe_ratio = 0
        
        # Sortino ratio (downside deviation)
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0:
            downside_deviation = downside_returns.std() * np.sqrt(periods_per_year)
            if downside_deviation != 0:
                sortino_ratio = (annualized_return - self.risk_free_rate) / downside_deviation
            else:
                sortino_ratio = float('inf')
        else:
            sortino_ratio = float('inf')
        
        # Maximum drawdown
        cumulative_returns = (1 + returns).cumprod()
        rolling_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # Calmar ratio
        if max_drawdown != 0:
            calmar_ratio = annualized_return / abs(max_drawdown)
        else:
            calmar_ratio = float('inf')
        
        # Value at Risk and Expected Shortfall
        var_95 = -returns.quantile(0.05)
        tail_losses = returns[returns < -var_95]
        expected_shortfall = -tail_losses.mean() if len(tail_losses) > 0 else var_95
        
        # Distribution metrics
        skewness = returns.skew()
        kurtosis = returns.kurtosis()
        
        # Beta and alpha (if benchmark provided)
        beta = np.nan
        alpha = np.nan
        correlation = np.nan
        information_ratio = np.nan
        
        if benchmark_returns is not None and len(benchmark_returns) > 0:
            # Align returns
            aligned_returns, aligned_benchmark = returns.align(benchmark_returns, join='inner')
            
            if len(aligned_returns) > 1:
                correlation = aligned_returns.corr(aligned_benchmark)
                
                if aligned_benchmark.var() != 0:
                    beta = aligned_returns.cov(aligned_benchmark) / aligned_benchmark.var()
                    
                    # Alpha (Jensen's alpha)
                    benchmark_excess = aligned_benchmark - (self.risk_free_rate / periods_per_year)
                    expected_return = (self.risk_free_rate / periods_per_year) + beta * benchmark_excess.mean()
                    alpha = (aligned_returns.mean() - expected_return) * periods_per_year
                    
                    # Information ratio
                    tracking_error = (aligned_returns - aligned_benchmark).std() * np.sqrt(periods_per_year)
                    if tracking_error != 0:
                        information_ratio = alpha / tracking_error
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'max_drawdown': max_drawdown,
            'var_95': var_95,
            'expected_shortfall': expected_shortfall,
            'skewness': skewness,
            'kurtosis': kurtosis,
            'beta': beta,
            'alpha': alpha,
            'correlation': correlation,
            'information_ratio': information_ratio,
            'periods_analyzed': len(returns),
            'periods_per_year': periods_per_year
        }
    
    def analyze_drawdowns(self, 
                         equity_curve: pd.Series,
                         top_n: int = 10) -> Dict[str, Any]:
        """
        Analyze drawdown periods in detail.
        
        Args:
            equity_curve: Series of portfolio values
            top_n: Number of worst drawdowns to analyze
            
        Returns:
            Dictionary with drawdown analysis
        """
        if equity_curve.empty:
            return {}
        
        # Calculate drawdowns
        rolling_max = equity_curve.expanding().max()
        drawdown = (equity_curve - rolling_max) / rolling_max
        
        # Find drawdown periods
        in_drawdown = drawdown < 0
        drawdown_periods = []
        
        start_date = None
        for date, is_dd in in_drawdown.items():
            if is_dd and start_date is None:
                # Start of drawdown
                start_date = date
            elif not is_dd and start_date is not None:
                # End of drawdown
                end_date = date
                period_drawdown = drawdown[start_date:end_date]
                max_dd = period_drawdown.min()
                duration = (end_date - start_date).days
                
                # Recovery analysis
                recovery_date = None
                recovery_periods = 0
                start_value = equity_curve[start_date]
                
                for future_date in equity_curve[end_date:].index:
                    if equity_curve[future_date] >= start_value:
                        recovery_date = future_date
                        recovery_periods = (future_date - end_date).days
                        break
                
                drawdown_periods.append({
                    'start_date': start_date,
                    'end_date': end_date,
                    'recovery_date': recovery_date,
                    'max_drawdown': max_dd,
                    'duration_days': duration,
                    'recovery_days': recovery_periods,
                    'start_value': start_value,
                    'trough_value': equity_curve[period_drawdown.idxmin()],
                    'end_value': equity_curve[end_date]
                })
                
                start_date = None
        
        # Handle ongoing drawdown
        if start_date is not None:
            period_drawdown = drawdown[start_date:]
            max_dd = period_drawdown.min()
            duration = (equity_curve.index[-1] - start_date).days
            
            drawdown_periods.append({
                'start_date': start_date,
                'end_date': equity_curve.index[-1],
                'recovery_date': None,
                'max_drawdown': max_dd,
                'duration_days': duration,
                'recovery_days': None,
                'start_value': equity_curve[start_date],
                'trough_value': equity_curve[period_drawdown.idxmin()],
                'end_value': equity_curve.iloc[-1],
                'ongoing': True
            })
        
        # Sort by severity and take top N
        drawdown_periods.sort(key=lambda x: x['max_drawdown'])
        top_drawdowns = drawdown_periods[:top_n]
        
        # Calculate summary statistics
        if drawdown_periods:
            avg_drawdown = np.mean([dd['max_drawdown'] for dd in drawdown_periods])
            avg_duration = np.mean([dd['duration_days'] for dd in drawdown_periods])
            avg_recovery = np.mean([dd['recovery_days'] for dd in drawdown_periods 
                                  if dd['recovery_days'] is not None])
            max_duration = max([dd['duration_days'] for dd in drawdown_periods])
            
            recovery_periods = [dd for dd in drawdown_periods if dd['recovery_days'] is not None]
            recovery_rate = len(recovery_periods) / len(drawdown_periods) if drawdown_periods else 0
        else:
            avg_drawdown = 0
            avg_duration = 0
            avg_recovery = 0
            max_duration = 0
            recovery_rate = 1
        
        return {
            'drawdown_periods': top_drawdowns,
            'total_drawdown_periods': len(drawdown_periods),
            'avg_drawdown': avg_drawdown,
            'max_drawdown': drawdown.min(),
            'avg_duration_days': avg_duration,
            'max_duration_days': max_duration,
            'avg_recovery_days': avg_recovery,
            'recovery_rate': recovery_rate,
            'current_drawdown': drawdown.iloc[-1],
            'time_in_drawdown': (in_drawdown.sum() / len(in_drawdown)) * 100
        }
    
    def analyze_trades(self, trade_history: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze trade history for performance insights.
        
        Args:
            trade_history: DataFrame with trade data
            
        Returns:
            Dictionary with trade analysis
        """
        if trade_history.empty:
            return {}
        
        # Pair buy and sell trades
        trades_by_symbol = {}
        for _, trade in trade_history.iterrows():
            symbol = trade['symbol']
            if symbol not in trades_by_symbol:
                trades_by_symbol[symbol] = {'buys': [], 'sells': []}
            
            if trade['side'] == 'buy':
                trades_by_symbol[symbol]['buys'].append(trade)
            else:
                trades_by_symbol[symbol]['sells'].append(trade)
        
        # Calculate round-trip trades
        round_trips = []
        for symbol, trades in trades_by_symbol.items():
            buys = sorted(trades['buys'], key=lambda x: x.name)  # Sort by timestamp
            sells = sorted(trades['sells'], key=lambda x: x.name)
            
            # Simple FIFO matching
            i, j = 0, 0
            position = 0
            
            while i < len(buys) and j < len(sells):
                buy_trade = buys[i]
                sell_trade = sells[j]
                
                if buy_trade.name <= sell_trade.name:  # Buy comes first
                    position += buy_trade['quantity']
                    i += 1
                else:  # Sell comes first
                    if position > 0:
                        # Calculate P&L for the trade
                        trade_quantity = min(position, sell_trade['quantity'])
                        pnl = (sell_trade['price'] - buy_trade['price']) * trade_quantity
                        pnl -= buy_trade['commission'] + sell_trade['commission']
                        pnl -= buy_trade['slippage'] + sell_trade['slippage']
                        
                        # Calculate holding period
                        holding_period = (sell_trade.name - buy_trade.name).days
                        
                        round_trips.append({
                            'symbol': symbol,
                            'entry_date': buy_trade.name,
                            'exit_date': sell_trade.name,
                            'entry_price': buy_trade['price'],
                            'exit_price': sell_trade['price'],
                            'quantity': trade_quantity,
                            'pnl': pnl,
                            'pnl_pct': pnl / (buy_trade['price'] * trade_quantity),
                            'holding_period_days': holding_period,
                            'strategy': buy_trade.get('strategy', 'Unknown')
                        })
                        
                        position -= trade_quantity
                    j += 1
        
        if not round_trips:
            return {'total_trades': 0}
        
        # Calculate trade statistics
        round_trips_df = pd.DataFrame(round_trips)
        
        winning_trades = round_trips_df[round_trips_df['pnl'] > 0]
        losing_trades = round_trips_df[round_trips_df['pnl'] < 0]
        
        total_trades = len(round_trips_df)
        win_rate = len(winning_trades) / total_trades if total_trades > 0 else 0
        
        avg_win = winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0
        avg_loss = losing_trades['pnl'].mean() if len(losing_trades) > 0 else 0
        
        largest_win = winning_trades['pnl'].max() if len(winning_trades) > 0 else 0
        largest_loss = losing_trades['pnl'].min() if len(losing_trades) > 0 else 0
        
        # Profit factor
        gross_profit = winning_trades['pnl'].sum() if len(winning_trades) > 0 else 0
        gross_loss = abs(losing_trades['pnl'].sum()) if len(losing_trades) > 0 else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # Holding period analysis
        avg_holding_period = round_trips_df['holding_period_days'].mean()
        
        # Consecutive wins/losses
        consecutive_wins = self._calculate_consecutive_runs(round_trips_df['pnl'] > 0)
        consecutive_losses = self._calculate_consecutive_runs(round_trips_df['pnl'] < 0)
        
        # Monthly performance
        round_trips_df['month'] = pd.to_datetime(round_trips_df['entry_date']).dt.to_period('M')
        monthly_pnl = round_trips_df.groupby('month')['pnl'].sum()
        
        return {
            'total_trades': total_trades,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'largest_win': largest_win,
            'largest_loss': largest_loss,
            'profit_factor': profit_factor,
            'gross_profit': gross_profit,
            'gross_loss': gross_loss,
            'avg_holding_period_days': avg_holding_period,
            'max_consecutive_wins': consecutive_wins,
            'max_consecutive_losses': consecutive_losses,
            'monthly_pnl': monthly_pnl.to_dict(),
            'trade_details': round_trips_df,
            'avg_pnl_per_trade': round_trips_df['pnl'].mean(),
            'pnl_std': round_trips_df['pnl'].std()
        }
    
    def _calculate_consecutive_runs(self, boolean_series: pd.Series) -> int:
        """Calculate maximum consecutive runs of True values."""
        if boolean_series.empty:
            return 0
        
        max_run = 0
        current_run = 0
        
        for value in boolean_series:
            if value:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 0
        
        return max_run
    
    def calculate_rolling_metrics(self, 
                                returns: pd.Series,
                                window: int = 252) -> pd.DataFrame:
        """
        Calculate rolling performance metrics.
        
        Args:
            returns: Series of period returns
            window: Rolling window size
            
        Returns:
            DataFrame with rolling metrics
        """
        if len(returns) < window:
            return pd.DataFrame()
        
        rolling_metrics = pd.DataFrame(index=returns.index)
        
        # Rolling return metrics
        rolling_metrics['rolling_return'] = returns.rolling(window).apply(
            lambda x: (1 + x).prod() - 1
        )
        rolling_metrics['rolling_volatility'] = returns.rolling(window).std() * np.sqrt(252)
        
        # Rolling Sharpe ratio
        excess_returns = returns - (self.risk_free_rate / 252)
        rolling_metrics['rolling_sharpe'] = (
            excess_returns.rolling(window).mean() / returns.rolling(window).std() * np.sqrt(252)
        )
        
        # Rolling max drawdown
        cumulative_returns = (1 + returns).cumprod()
        rolling_metrics['rolling_max_dd'] = cumulative_returns.rolling(window).apply(
            lambda x: ((x - x.expanding().max()) / x.expanding().max()).min()
        )
        
        return rolling_metrics.dropna()
    
    def compare_strategies(self, 
                          strategy_results: Dict[str, Dict]) -> pd.DataFrame:
        """
        Compare multiple strategies side by side.
        
        Args:
            strategy_results: Dictionary with strategy name -> results
            
        Returns:
            DataFrame comparing strategies
        """
        comparison_data = []
        
        for strategy_name, results in strategy_results.items():
            if 'performance_metrics' in results:
                metrics = results['performance_metrics'].copy()
                metrics['strategy_name'] = strategy_name
                comparison_data.append(metrics)
        
        if not comparison_data:
            return pd.DataFrame()
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df.set_index('strategy_name', inplace=True)
        
        # Rank strategies by Sharpe ratio
        if 'sharpe_ratio' in comparison_df.columns:
            comparison_df['sharpe_rank'] = comparison_df['sharpe_ratio'].rank(ascending=False)
        
        return comparison_df.sort_values('sharpe_ratio', ascending=False)
    
    def _infer_frequency(self, series: pd.Series) -> int:
        """Infer the frequency of a time series and return periods per year."""
        if len(series) < 2:
            return 252  # Default to daily
        
        # Calculate median time difference
        time_diffs = series.index.to_series().diff().dropna()
        median_diff = time_diffs.median()
        
        # Convert to days
        if hasattr(median_diff, 'days'):
            days = median_diff.days
        else:
            days = median_diff / pd.Timedelta(days=1)
        
        # Determine periods per year
        if days <= 1:
            return 252  # Daily
        elif days <= 7:
            return 52   # Weekly
        elif days <= 31:
            return 12   # Monthly
        else:
            return 4    # Quarterly
    
    def generate_performance_report(self, 
                                  backtest_results: Dict[str, Any],
                                  benchmark_data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Generate comprehensive performance report.
        
        Args:
            backtest_results: Results from backtesting
            benchmark_data: Optional benchmark data for comparison
            
        Returns:
            Dictionary with comprehensive performance analysis
        """
        report = {}
        
        # Extract data from backtest results
        equity_curve = backtest_results.get('equity_curve', pd.Series())
        trade_history = backtest_results.get('trade_history', pd.DataFrame())
        
        if not equity_curve.empty:
            returns = equity_curve.pct_change().dropna()
            
            # Calculate benchmark returns if provided
            benchmark_returns = None
            if benchmark_data is not None and not benchmark_data.empty:
                benchmark_returns = benchmark_data['close'].pct_change().dropna()
            
            # Returns analysis
            report['returns_metrics'] = self.calculate_returns_metrics(returns, benchmark_returns)
            
            # Drawdown analysis
            report['drawdown_analysis'] = self.analyze_drawdowns(equity_curve)
            
            # Rolling metrics
            if len(returns) >= 60:  # At least 60 periods for rolling analysis
                report['rolling_metrics'] = self.calculate_rolling_metrics(returns, window=60)
        
        # Trade analysis
        if not trade_history.empty:
            report['trade_analysis'] = self.analyze_trades(trade_history)
        
        # Strategy info
        report['strategy_info'] = {
            'strategy_name': backtest_results.get('strategy_name', 'Unknown'),
            'backtest_period': {
                'start': equity_curve.index[0] if not equity_curve.empty else None,
                'end': equity_curve.index[-1] if not equity_curve.empty else None,
                'days': (equity_curve.index[-1] - equity_curve.index[0]).days if len(equity_curve) > 1 else 0
            }
        }
        
        return report
    
    def plot_performance(self, 
                        backtest_results: Dict[str, Any],
                        benchmark_data: Optional[pd.DataFrame] = None,
                        save_path: Optional[str] = None) -> None:
        """
        Create performance visualization plots.
        
        Args:
            backtest_results: Results from backtesting
            benchmark_data: Optional benchmark data
            save_path: Optional path to save plots
        """
        if not PLOTTING_AVAILABLE:
            logger.warning("Plotting not available. Install matplotlib and seaborn.")
            return
        
        equity_curve = backtest_results.get('equity_curve', pd.Series())
        trade_history = backtest_results.get('trade_history', pd.DataFrame())
        
        if equity_curve.empty:
            logger.warning("No equity curve data to plot")
            return
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f"Performance Analysis: {backtest_results.get('strategy_name', 'Strategy')}", 
                    fontsize=16)
        
        # 1. Equity curve
        ax1 = axes[0, 0]
        ax1.plot(equity_curve.index, equity_curve.values, label='Strategy', linewidth=2)
        
        if benchmark_data is not None and not benchmark_data.empty:
            # Normalize benchmark to same starting value
            benchmark_normalized = (benchmark_data['close'] / benchmark_data['close'].iloc[0]) * equity_curve.iloc[0]
            ax1.plot(benchmark_data.index, benchmark_normalized, 
                    label=f'{self.benchmark_symbol} Benchmark', alpha=0.7)
        
        ax1.set_title('Equity Curve')
        ax1.set_ylabel('Portfolio Value')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Drawdown
        ax2 = axes[0, 1]
        rolling_max = equity_curve.expanding().max()
        drawdown = (equity_curve - rolling_max) / rolling_max * 100
        ax2.fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red')
        ax2.plot(drawdown.index, drawdown.values, color='red', linewidth=1)
        ax2.set_title('Drawdown (%)')
        ax2.set_ylabel('Drawdown %')
        ax2.grid(True, alpha=0.3)
        
        # 3. Monthly returns heatmap
        ax3 = axes[1, 0]
        if len(equity_curve) > 30:  # At least a month of data
            returns = equity_curve.pct_change().dropna()
            monthly_returns = returns.resample('M').apply(lambda x: (1 + x).prod() - 1) * 100
            
            if len(monthly_returns) > 0:
                monthly_returns_pivot = monthly_returns.groupby([
                    monthly_returns.index.year, 
                    monthly_returns.index.month
                ]).first().unstack().fillna(0)
                
                sns.heatmap(monthly_returns_pivot, annot=True, fmt='.1f', 
                          cmap='RdYlGn', center=0, ax=ax3)
                ax3.set_title('Monthly Returns (%)')
                ax3.set_ylabel('Year')
                ax3.set_xlabel('Month')
        
        # 4. Trade analysis
        ax4 = axes[1, 1]
        if not trade_history.empty:
            trade_analysis = self.analyze_trades(trade_history)
            
            if 'trade_details' in trade_analysis:
                trade_details = trade_analysis['trade_details']
                
                # Plot cumulative P&L
                cumulative_pnl = trade_details['pnl'].cumsum()
                ax4.plot(range(len(cumulative_pnl)), cumulative_pnl, linewidth=2)
                ax4.set_title('Cumulative Trade P&L')
                ax4.set_xlabel('Trade Number')
                ax4.set_ylabel('Cumulative P&L')
                ax4.grid(True, alpha=0.3)
                
                # Add win/loss markers
                wins = trade_details['pnl'] > 0
                ax4.scatter(range(len(wins)), cumulative_pnl, 
                          c=['green' if w else 'red' for w in wins], 
                          alpha=0.6, s=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance plots saved to {save_path}")
        
        plt.show()