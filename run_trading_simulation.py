#!/usr/bin/env python3
"""
Trading Simulation Post-Processing Script
Runs the best algorithm from ML evaluation on historical data with realistic trading constraints
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
import plotext as ptx
from dataclasses import dataclass
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_simulation.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)
console = Console()

# Trading constants
INITIAL_CAPITAL = 1000.0
TRADING_FEE_RATE = 0.001  # 0.1% per trade
MIN_TRADE_AMOUNT = 10.0  # Minimum $10 per trade
MARKET_OPEN_HOUR = 9
MARKET_CLOSE_HOUR = 17
MAX_POSITION_SIZE = 0.25  # Max 25% of portfolio in single position

@dataclass
class Trade:
    """Represents a single trade"""
    timestamp: datetime
    symbol: str
    action: str  # BUY, SELL
    quantity: float
    price: float
    fee: float
    confidence: float
    portfolio_value_before: float
    portfolio_value_after: float

@dataclass
class Position:
    """Represents a position in a cryptocurrency"""
    symbol: str
    quantity: float
    avg_price: float
    current_price: float
    value: float
    pnl: float
    pnl_percent: float

class TradingSimulator:
    """Simulates trading based on ML predictions"""
    
    def __init__(self, model_path: str, data_dir: str = "historical_data"):
        self.model_path = Path(model_path)
        self.data_dir = Path(data_dir)
        self.console = console
        self.trades: List[Trade] = []
        self.daily_portfolios: List[Dict] = []
        
    def load_best_model(self) -> Tuple[str, Dict]:
        """Load the best model and its metadata"""
        try:
            # Find the latest evaluation results
            eval_files = list(Path(".").glob("ml_evaluation_*.json"))
            if not eval_files:
                raise FileNotFoundError("No evaluation results found")
            
            latest_eval = max(eval_files, key=lambda p: p.stat().st_mtime)
            
            with open(latest_eval, 'r') as f:
                results = json.load(f)
            
            # Find best performing algorithm
            best_algo = None
            best_score = -float('inf')
            
            for algo, metrics in results.items():
                if isinstance(metrics, dict) and 'test_accuracy' in metrics:
                    if metrics['test_accuracy'] > best_score:
                        best_score = metrics['test_accuracy']
                        best_algo = algo
            
            if not best_algo:
                raise ValueError("No valid algorithm found in results")
            
            logger.info(f"Best algorithm: {best_algo} with accuracy: {best_score:.4f}")
            
            # Load the corresponding model
            model_file = self.model_path / f"{best_algo}_model.pkl"
            if not model_file.exists():
                raise FileNotFoundError(f"Model file not found: {model_file}")
            
            return best_algo, results[best_algo]
            
        except Exception as e:
            logger.error(f"Error loading best model: {e}")
            raise
    
    def load_predictions(self, algo_name: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Load or generate predictions for the given period"""
        try:
            # Load predictions from the ML evaluation output
            predictions_file = Path(f"predictions_{algo_name}.csv")
            
            if predictions_file.exists():
                predictions = pd.read_csv(predictions_file, parse_dates=['date'])
                # Filter for date range
                predictions = predictions[
                    (predictions['date'] >= start_date) & 
                    (predictions['date'] <= end_date)
                ]
            else:
                # Generate predictions using the loaded model
                logger.info("Generating predictions for simulation period...")
                predictions = self._generate_predictions(algo_name, start_date, end_date)
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error loading predictions: {e}")
            raise
    
    def _generate_predictions(self, algo_name: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Generate predictions using the trained model"""
        # Import the ML evaluation module
        sys.path.insert(0, str(Path.cwd()))
        from ml_comprehensive_evaluation import MLEvaluator
        
        evaluator = MLEvaluator()
        
        # Get top coins
        top_coins = self._get_top_coins()
        
        # Generate predictions for each coin
        all_predictions = []
        
        for symbol in top_coins:
            try:
                # Load historical data
                data = evaluator.load_data(symbol)
                if data is None:
                    continue
                
                # Filter for date range
                data = data[(data.index >= start_date) & (data.index <= end_date)]
                
                if len(data) < 30:  # Need at least 30 days
                    continue
                
                # Load model and predict
                model = evaluator.load_model(algo_name, symbol)
                if model is None:
                    continue
                
                # Prepare features
                features = evaluator.prepare_features(data)
                predictions = model.predict_proba(features)
                
                # Create predictions DataFrame
                pred_df = pd.DataFrame({
                    'date': data.index,
                    'symbol': symbol,
                    'prediction': model.predict(features),
                    'confidence': predictions.max(axis=1),
                    'buy_prob': predictions[:, 0],  # Assuming 0 is BUY
                    'hold_prob': predictions[:, 1],  # Assuming 1 is HOLD
                    'sell_prob': predictions[:, 2],  # Assuming 2 is SELL
                    'close_price': data['close'].values
                })
                
                all_predictions.append(pred_df)
                
            except Exception as e:
                logger.warning(f"Error generating predictions for {symbol}: {e}")
                continue
        
        if all_predictions:
            return pd.concat(all_predictions, ignore_index=True)
        else:
            raise ValueError("No predictions could be generated")
    
    def _get_top_coins(self, n: int = 20) -> List[str]:
        """Get top N coins by market cap"""
        try:
            # Try to load from recent evaluation
            coins_file = Path("top_coins.json")
            if coins_file.exists():
                with open(coins_file, 'r') as f:
                    coins = json.load(f)
                return coins[:n]
            
            # Fallback to common coins
            return ['BTC', 'ETH', 'BNB', 'XRP', 'SOL', 'ADA', 'DOGE', 'AVAX', 
                    'DOT', 'MATIC', 'LINK', 'LTC', 'BCH', 'ALGO', 'ATOM'][:n]
                    
        except Exception as e:
            logger.warning(f"Error loading top coins: {e}")
            return ['BTC', 'ETH', 'BNB'][:n]
    
    def simulate_trading(self, predictions: pd.DataFrame, start_date: datetime, 
                        include_fees: bool = True) -> Dict[str, Any]:
        """Simulate trading for a 30-day period"""
        capital = INITIAL_CAPITAL
        positions: Dict[str, Dict] = {}  # symbol -> {quantity, avg_price}
        trades = []
        daily_values = []
        
        # Group predictions by date
        predictions_by_date = predictions.groupby('date')
        
        # Simulate each trading day
        for date, day_predictions in predictions_by_date:
            # Check if market is open (simplified)
            if date.weekday() >= 5:  # Weekend
                continue
            
            if date.hour < MARKET_OPEN_HOUR or date.hour >= MARKET_CLOSE_HOUR:
                continue
            
            # Sort by confidence for this day
            day_predictions = day_predictions.sort_values('confidence', ascending=False)
            
            # Calculate current portfolio value
            portfolio_value = capital
            for symbol, pos in positions.items():
                current_price = day_predictions[day_predictions['symbol'] == symbol]['close_price'].iloc[0] \
                               if symbol in day_predictions['symbol'].values else pos['avg_price']
                portfolio_value += pos['quantity'] * current_price
            
            # Execute trades based on predictions
            for _, pred in day_predictions.iterrows():
                symbol = pred['symbol']
                action = pred['prediction']
                confidence = pred['confidence']
                price = pred['close_price']
                
                if action == 'BUY':
                    # Calculate position size based on confidence
                    position_size = min(
                        capital * confidence * 0.5,  # Max 50% of capital based on confidence
                        capital * MAX_POSITION_SIZE,  # Max 25% absolute limit
                        capital - MIN_TRADE_AMOUNT  # Leave minimum for other trades
                    )
                    
                    if position_size >= MIN_TRADE_AMOUNT:
                        quantity = position_size / price
                        fee = position_size * TRADING_FEE_RATE if include_fees else 0
                        
                        if capital >= position_size + fee:
                            # Execute buy
                            capital -= (position_size + fee)
                            
                            if symbol in positions:
                                # Average in
                                old_qty = positions[symbol]['quantity']
                                old_avg = positions[symbol]['avg_price']
                                positions[symbol]['quantity'] += quantity
                                positions[symbol]['avg_price'] = \
                                    (old_qty * old_avg + quantity * price) / (old_qty + quantity)
                            else:
                                positions[symbol] = {
                                    'quantity': quantity,
                                    'avg_price': price
                                }
                            
                            trades.append(Trade(
                                timestamp=date,
                                symbol=symbol,
                                action='BUY',
                                quantity=quantity,
                                price=price,
                                fee=fee,
                                confidence=confidence,
                                portfolio_value_before=portfolio_value,
                                portfolio_value_after=capital + sum(
                                    pos['quantity'] * price for pos in positions.values()
                                )
                            ))
                
                elif action == 'SELL' and symbol in positions:
                    # Sell percentage based on confidence
                    sell_percentage = confidence * 0.7  # Max 70% sell based on confidence
                    quantity_to_sell = positions[symbol]['quantity'] * sell_percentage
                    
                    if quantity_to_sell * price >= MIN_TRADE_AMOUNT:
                        # Execute sell
                        revenue = quantity_to_sell * price
                        fee = revenue * TRADING_FEE_RATE if include_fees else 0
                        capital += (revenue - fee)
                        
                        positions[symbol]['quantity'] -= quantity_to_sell
                        
                        if positions[symbol]['quantity'] < 0.0001:  # Clean up tiny positions
                            del positions[symbol]
                        
                        trades.append(Trade(
                            timestamp=date,
                            symbol=symbol,
                            action='SELL',
                            quantity=quantity_to_sell,
                            price=price,
                            fee=fee,
                            confidence=confidence,
                            portfolio_value_before=portfolio_value,
                            portfolio_value_after=capital + sum(
                                pos['quantity'] * price for pos in positions.values()
                            )
                        ))
            
            # Record daily portfolio value
            end_portfolio_value = capital
            for symbol, pos in positions.items():
                current_price = day_predictions[day_predictions['symbol'] == symbol]['close_price'].iloc[0] \
                               if symbol in day_predictions['symbol'].values else pos['avg_price']
                end_portfolio_value += pos['quantity'] * current_price
            
            daily_values.append({
                'date': date,
                'portfolio_value': end_portfolio_value,
                'cash': capital,
                'positions_value': end_portfolio_value - capital,
                'num_positions': len(positions),
                'num_trades': len([t for t in trades if t.timestamp.date() == date.date()])
            })
        
        # Calculate final metrics
        final_value = capital
        for symbol, pos in positions.items():
            # Use last known price
            last_price = predictions[predictions['symbol'] == symbol]['close_price'].iloc[-1]
            final_value += pos['quantity'] * last_price
        
        return {
            'initial_capital': INITIAL_CAPITAL,
            'final_value': final_value,
            'total_return': (final_value - INITIAL_CAPITAL) / INITIAL_CAPITAL,
            'trades': trades,
            'daily_values': daily_values,
            'final_positions': positions,
            'total_fees': sum(t.fee for t in trades)
        }
    
    def calculate_benchmark_performance(self, predictions: pd.DataFrame) -> Dict[str, float]:
        """Calculate buy-and-hold benchmark performance"""
        # Get unique symbols
        symbols = predictions['symbol'].unique()
        
        # Equal weight portfolio
        position_size = INITIAL_CAPITAL / len(symbols)
        
        benchmark_value = 0
        for symbol in symbols:
            symbol_data = predictions[predictions['symbol'] == symbol]
            if len(symbol_data) > 0:
                start_price = symbol_data['close_price'].iloc[0]
                end_price = symbol_data['close_price'].iloc[-1]
                
                quantity = position_size / start_price
                benchmark_value += quantity * end_price
        
        return {
            'initial_capital': INITIAL_CAPITAL,
            'final_value': benchmark_value,
            'total_return': (benchmark_value - INITIAL_CAPITAL) / INITIAL_CAPITAL
        }
    
    def calculate_metrics(self, results: Dict) -> Dict[str, float]:
        """Calculate comprehensive performance metrics"""
        daily_values = pd.DataFrame(results['daily_values'])
        daily_values['returns'] = daily_values['portfolio_value'].pct_change()
        
        # Basic metrics
        total_return = results['total_return']
        num_trades = len(results['trades'])
        
        # Risk metrics
        sharpe_ratio = self._calculate_sharpe_ratio(daily_values['returns'].dropna())
        max_drawdown = self._calculate_max_drawdown(daily_values['portfolio_value'])
        
        # Trade metrics
        winning_trades = [t for t in results['trades'] 
                         if t.portfolio_value_after > t.portfolio_value_before]
        losing_trades = [t for t in results['trades']
                        if t.portfolio_value_after < t.portfolio_value_before]
        
        win_rate = len(winning_trades) / num_trades if num_trades > 0 else 0
        
        avg_win = np.mean([t.portfolio_value_after - t.portfolio_value_before 
                          for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t.portfolio_value_before - t.portfolio_value_after
                           for t in losing_trades]) if losing_trades else 0
        
        profit_factor = (avg_win * len(winning_trades)) / (avg_loss * len(losing_trades)) \
                       if losing_trades and avg_loss > 0 else float('inf')
        
        return {
            'total_return': total_return,
            'final_value': results['final_value'],
            'num_trades': num_trades,
            'win_rate': win_rate,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'profit_factor': profit_factor,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'total_fees': results['total_fees'],
            'avg_daily_return': daily_values['returns'].mean() * 100,
            'volatility': daily_values['returns'].std() * np.sqrt(252) * 100
        }
    
    def _calculate_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio"""
        if len(returns) < 2:
            return 0
        
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        
        if excess_returns.std() == 0:
            return 0
        
        return np.sqrt(252) * excess_returns.mean() / excess_returns.std()
    
    def _calculate_max_drawdown(self, values: pd.Series) -> float:
        """Calculate maximum drawdown"""
        cummax = values.cummax()
        drawdown = (values - cummax) / cummax
        return drawdown.min()
    
    def generate_report(self, all_results: List[Dict], output_file: str):
        """Generate comprehensive markdown report"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        with open(output_file, 'w') as f:
            f.write(f"# Trading Simulation Report\n")
            f.write(f"Generated: {timestamp}\n\n")
            
            # Summary table
            f.write("## Executive Summary\n\n")
            
            # Calculate aggregate metrics
            total_periods = len(all_results)
            avg_return_with_fees = np.mean([r['with_fees']['total_return'] for r in all_results])
            avg_return_without_fees = np.mean([r['without_fees']['total_return'] for r in all_results])
            
            f.write(f"- **Simulation Period**: Last 24 months (in 30-day rolling periods)\n")
            f.write(f"- **Initial Capital per Period**: ${INITIAL_CAPITAL:,.2f}\n")
            f.write(f"- **Total Periods Simulated**: {total_periods}\n")
            f.write(f"- **Average Return (with fees)**: {avg_return_with_fees*100:.2f}%\n")
            f.write(f"- **Average Return (without fees)**: {avg_return_without_fees*100:.2f}%\n\n")
            
            # Monthly results table
            f.write("## Monthly Results\n\n")
            f.write("| Period | Start Date | End Date | Return (w/ fees) | Return (w/o fees) | Final Value (w/ fees) | Final Value (w/o fees) | Benchmark | Trades |\n")
            f.write("|--------|------------|----------|------------------|-------------------|----------------------|------------------------|-----------|--------|\n")
            
            for i, result in enumerate(all_results):
                f.write(f"| {i+1} | {result['start_date']} | {result['end_date']} | "
                       f"{result['with_fees']['total_return']*100:+.2f}% | "
                       f"{result['without_fees']['total_return']*100:+.2f}% | "
                       f"${result['with_fees']['final_value']:,.2f} | "
                       f"${result['without_fees']['final_value']:,.2f} | "
                       f"{result['benchmark']['total_return']*100:+.2f}% | "
                       f"{result['with_fees']['num_trades']} |\n")
            
            # Performance metrics
            f.write("\n## Performance Metrics\n\n")
            
            # Aggregate metrics
            all_metrics_with_fees = [r['with_fees_metrics'] for r in all_results]
            all_metrics_without_fees = [r['without_fees_metrics'] for r in all_results]
            
            f.write("### With Trading Fees\n")
            f.write(f"- **Average Sharpe Ratio**: {np.mean([m['sharpe_ratio'] for m in all_metrics_with_fees]):.3f}\n")
            f.write(f"- **Average Max Drawdown**: {np.mean([m['max_drawdown'] for m in all_metrics_with_fees])*100:.2f}%\n")
            f.write(f"- **Average Win Rate**: {np.mean([m['win_rate'] for m in all_metrics_with_fees])*100:.2f}%\n")
            f.write(f"- **Total Fees Paid**: ${sum([r['with_fees']['total_fees'] for r in all_results]):,.2f}\n\n")
            
            f.write("### Without Trading Fees\n")
            f.write(f"- **Average Sharpe Ratio**: {np.mean([m['sharpe_ratio'] for m in all_metrics_without_fees]):.3f}\n")
            f.write(f"- **Average Max Drawdown**: {np.mean([m['max_drawdown'] for m in all_metrics_without_fees])*100:.2f}%\n")
            f.write(f"- **Average Win Rate**: {np.mean([m['win_rate'] for m in all_metrics_without_fees])*100:.2f}%\n\n")
            
            # Best and worst months
            best_month_idx = np.argmax([r['with_fees']['total_return'] for r in all_results])
            worst_month_idx = np.argmin([r['with_fees']['total_return'] for r in all_results])
            
            f.write("## Best and Worst Periods\n\n")
            f.write(f"### Best Period (#{best_month_idx + 1})\n")
            f.write(f"- **Period**: {all_results[best_month_idx]['start_date']} to {all_results[best_month_idx]['end_date']}\n")
            f.write(f"- **Return**: {all_results[best_month_idx]['with_fees']['total_return']*100:+.2f}%\n")
            f.write(f"- **Final Value**: ${all_results[best_month_idx]['with_fees']['final_value']:,.2f}\n\n")
            
            f.write(f"### Worst Period (#{worst_month_idx + 1})\n")
            f.write(f"- **Period**: {all_results[worst_month_idx]['start_date']} to {all_results[worst_month_idx]['end_date']}\n")
            f.write(f"- **Return**: {all_results[worst_month_idx]['with_fees']['total_return']*100:+.2f}%\n")
            f.write(f"- **Final Value**: ${all_results[worst_month_idx]['with_fees']['final_value']:,.2f}\n\n")
            
            # Trading patterns
            f.write("## Trading Patterns\n\n")
            
            total_trades = sum([r['with_fees']['num_trades'] for r in all_results])
            avg_trades_per_period = total_trades / total_periods
            
            f.write(f"- **Total Trades**: {total_trades}\n")
            f.write(f"- **Average Trades per Period**: {avg_trades_per_period:.1f}\n")
            f.write(f"- **Average Trade Size**: ${INITIAL_CAPITAL / avg_trades_per_period:.2f}\n\n")
            
            # Risk Analysis
            f.write("## Risk Analysis\n\n")
            
            positive_months = sum(1 for r in all_results if r['with_fees']['total_return'] > 0)
            negative_months = total_periods - positive_months
            
            f.write(f"- **Positive Periods**: {positive_months} ({positive_months/total_periods*100:.1f}%)\n")
            f.write(f"- **Negative Periods**: {negative_months} ({negative_months/total_periods*100:.1f}%)\n")
            f.write(f"- **Best Period Return**: {max([r['with_fees']['total_return'] for r in all_results])*100:+.2f}%\n")
            f.write(f"- **Worst Period Return**: {min([r['with_fees']['total_return'] for r in all_results])*100:+.2f}%\n")
            f.write(f"- **Return Std Dev**: {np.std([r['with_fees']['total_return'] for r in all_results])*100:.2f}%\n\n")
            
            # Conclusion
            f.write("## Conclusion\n\n")
            
            if avg_return_with_fees > 0:
                f.write(f"The trading strategy generated positive average returns of {avg_return_with_fees*100:.2f}% per 30-day period ")
                f.write(f"(after fees), outperforming a simple buy-and-hold strategy in {sum(1 for r in all_results if r['with_fees']['total_return'] > r['benchmark']['total_return'])} ")
                f.write(f"out of {total_periods} periods.\n\n")
            else:
                f.write(f"The trading strategy generated negative average returns of {avg_return_with_fees*100:.2f}% per 30-day period ")
                f.write(f"(after fees). Consider reviewing the model or adjusting parameters.\n\n")
            
            impact_of_fees = (avg_return_without_fees - avg_return_with_fees) * 100
            f.write(f"Trading fees reduced returns by an average of {impact_of_fees:.2f}% per period.\n")
    
    def create_visualizations(self, all_results: List[Dict], output_dir: str):
        """Create comparison charts"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Extract data for plotting
        periods = []
        returns_with_fees = []
        returns_without_fees = []
        benchmark_returns = []
        
        for result in all_results:
            periods.append(result['start_date'])
            returns_with_fees.append(result['with_fees']['total_return'] * 100)
            returns_without_fees.append(result['without_fees']['total_return'] * 100)
            benchmark_returns.append(result['benchmark']['total_return'] * 100)
        
        # Console plot using plotext
        ptx.clear_plot()
        ptx.plot(periods, returns_with_fees, label="With Fees")
        ptx.plot(periods, returns_without_fees, label="Without Fees")
        ptx.plot(periods, benchmark_returns, label="Buy & Hold")
        ptx.title("Monthly Returns Comparison")
        ptx.xlabel("Period Start Date")
        ptx.ylabel("Return (%)")
        ptx.show()
        
        # Save matplotlib charts
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Returns comparison
        ax1.plot(periods, returns_with_fees, 'b-', label='With Fees', linewidth=2)
        ax1.plot(periods, returns_without_fees, 'g--', label='Without Fees', linewidth=2)
        ax1.plot(periods, benchmark_returns, 'r:', label='Buy & Hold', linewidth=2)
        ax1.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax1.set_title('Monthly Returns Comparison', fontsize=14)
        ax1.set_xlabel('Period Start Date')
        ax1.set_ylabel('Return (%)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Cumulative wealth
        cumulative_with_fees = [INITIAL_CAPITAL]
        cumulative_without_fees = [INITIAL_CAPITAL]
        cumulative_benchmark = [INITIAL_CAPITAL]
        
        for result in all_results:
            cumulative_with_fees.append(result['with_fees']['final_value'])
            cumulative_without_fees.append(result['without_fees']['final_value'])
            cumulative_benchmark.append(result['benchmark']['final_value'])
        
        ax2.plot(range(len(cumulative_with_fees)), cumulative_with_fees, 'b-', 
                label='With Fees', linewidth=2)
        ax2.plot(range(len(cumulative_without_fees)), cumulative_without_fees, 'g--', 
                label='Without Fees', linewidth=2)
        ax2.plot(range(len(cumulative_benchmark)), cumulative_benchmark, 'r:', 
                label='Buy & Hold', linewidth=2)
        ax2.set_title('Portfolio Value Evolution (Reset Each Month)', fontsize=14)
        ax2.set_xlabel('Period')
        ax2.set_ylabel('Portfolio Value ($)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / 'trading_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Distribution of returns
        plt.figure(figsize=(10, 6))
        plt.hist(returns_with_fees, bins=20, alpha=0.7, label='With Fees', color='blue')
        plt.hist(returns_without_fees, bins=20, alpha=0.7, label='Without Fees', color='green')
        plt.axvline(x=np.mean(returns_with_fees), color='blue', linestyle='--', 
                   label=f'Mean (w/ fees): {np.mean(returns_with_fees):.2f}%')
        plt.axvline(x=np.mean(returns_without_fees), color='green', linestyle='--',
                   label=f'Mean (w/o fees): {np.mean(returns_without_fees):.2f}%')
        plt.title('Distribution of Monthly Returns', fontsize=14)
        plt.xlabel('Return (%)')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_path / 'returns_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Visualizations saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Run trading simulation with best ML model')
    parser.add_argument('--model-path', type=str, default='model_weights',
                       help='Path to saved models directory')
    parser.add_argument('--data-dir', type=str, default='historical_data',
                       help='Path to historical data directory')
    parser.add_argument('--output', type=str, default='trading_simulation_report.md',
                       help='Output report filename')
    parser.add_argument('--months', type=int, default=24,
                       help='Number of months to simulate')
    parser.add_argument('--visualizations', action='store_true',
                       help='Generate visualization charts')
    
    args = parser.parse_args()
    
    # Create simulator
    simulator = TradingSimulator(args.model_path, args.data_dir)
    
    try:
        # Load best model
        console.print("[bold blue]Loading best performing model...[/bold blue]")
        best_algo, model_metrics = simulator.load_best_model()
        
        # Calculate simulation periods (rolling 30-day windows)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=args.months * 30)
        
        all_results = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console
        ) as progress:
            
            task = progress.add_task(f"[cyan]Simulating {args.months} periods...", 
                                    total=args.months)
            
            # Run simulation for each 30-day period
            for i in range(args.months):
                period_start = start_date + timedelta(days=i * 30)
                period_end = period_start + timedelta(days=30)
                
                if period_end > end_date:
                    break
                
                # Load predictions for this period
                predictions = simulator.load_predictions(best_algo, period_start, period_end)
                
                if len(predictions) == 0:
                    logger.warning(f"No predictions for period {period_start} to {period_end}")
                    continue
                
                # Run simulation with and without fees
                results_with_fees = simulator.simulate_trading(predictions, period_start, 
                                                             include_fees=True)
                results_without_fees = simulator.simulate_trading(predictions, period_start,
                                                                include_fees=False)
                
                # Calculate benchmark
                benchmark = simulator.calculate_benchmark_performance(predictions)
                
                # Calculate metrics
                metrics_with_fees = simulator.calculate_metrics(results_with_fees)
                metrics_without_fees = simulator.calculate_metrics(results_without_fees)
                
                all_results.append({
                    'start_date': period_start.strftime('%Y-%m-%d'),
                    'end_date': period_end.strftime('%Y-%m-%d'),
                    'with_fees': results_with_fees,
                    'without_fees': results_without_fees,
                    'benchmark': benchmark,
                    'with_fees_metrics': metrics_with_fees,
                    'without_fees_metrics': metrics_without_fees
                })
                
                progress.update(task, advance=1)
        
        # Generate report
        console.print("\n[bold green]Generating report...[/bold green]")
        simulator.generate_report(all_results, args.output)
        
        # Create visualizations
        if args.visualizations:
            console.print("[bold blue]Creating visualizations...[/bold blue]")
            simulator.create_visualizations(all_results, "trading_charts")
        
        # Print summary to console
        console.print("\n[bold cyan]═══ Trading Simulation Summary ═══[/bold cyan]")
        
        avg_return_with_fees = np.mean([r['with_fees']['total_return'] for r in all_results])
        avg_return_without_fees = np.mean([r['without_fees']['total_return'] for r in all_results])
        
        summary_table = Table(show_header=True, header_style="bold magenta")
        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("With Fees", justify="right")
        summary_table.add_column("Without Fees", justify="right")
        
        summary_table.add_row(
            "Average Monthly Return",
            f"{avg_return_with_fees*100:+.2f}%",
            f"{avg_return_without_fees*100:+.2f}%"
        )
        
        summary_table.add_row(
            "Total Periods",
            str(len(all_results)),
            str(len(all_results))
        )
        
        positive_with_fees = sum(1 for r in all_results if r['with_fees']['total_return'] > 0)
        positive_without_fees = sum(1 for r in all_results if r['without_fees']['total_return'] > 0)
        
        summary_table.add_row(
            "Winning Periods",
            f"{positive_with_fees} ({positive_with_fees/len(all_results)*100:.1f}%)",
            f"{positive_without_fees} ({positive_without_fees/len(all_results)*100:.1f}%)"
        )
        
        total_fees = sum([r['with_fees']['total_fees'] for r in all_results])
        summary_table.add_row(
            "Total Fees Paid",
            f"${total_fees:,.2f}",
            "$0.00"
        )
        
        console.print(summary_table)
        
        console.print(f"\n[bold green]✓ Report saved to: {args.output}[/bold green]")
        if args.visualizations:
            console.print(f"[bold green]✓ Charts saved to: trading_charts/[/bold green]")
        
    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        logger.error(f"Simulation failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()