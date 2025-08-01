"""
Backtesting Engine for Crypto Algorithmic Trading

This module provides comprehensive backtesting functionality to evaluate
trading strategies on historical data with realistic transaction costs,
slippage, and risk management considerations.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass
from datetime import datetime
import logging
from enum import Enum

from .strategies import BaseStrategy, Signal

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """Represents a single trade execution."""
    timestamp: datetime
    symbol: str
    side: str  # 'buy' or 'sell'
    quantity: float
    price: float
    commission: float
    slippage: float
    total_cost: float
    strategy_name: str


@dataclass
class Position:
    """Represents a trading position."""
    symbol: str
    quantity: float
    entry_price: float
    entry_time: datetime
    current_price: float
    unrealized_pnl: float
    realized_pnl: float = 0.0


class OrderType(Enum):
    """Order execution types."""
    MARKET = "market"
    LIMIT = "limit"


class BacktestingEngine:
    """
    Comprehensive backtesting engine for cryptocurrency trading strategies.
    
    Provides realistic simulation of trading with proper handling of:
    - Transaction costs and slippage
    - Position sizing and risk management
    - Portfolio tracking and performance metrics
    - Multiple strategies and asset support
    """
    
    def __init__(self,
                 initial_capital: float = 100000.0,
                 commission_rate: float = 0.001,  # 0.1% per trade
                 slippage_rate: float = 0.0005,   # 0.05% slippage
                 max_position_size: float = 0.1,  # 10% of portfolio per position
                 risk_free_rate: float = 0.02,    # 2% annual risk-free rate
                 compound_returns: bool = True):
        """
        Initialize backtesting engine.
        
        Args:
            initial_capital: Starting capital for backtesting
            commission_rate: Commission rate per trade (as decimal)
            slippage_rate: Slippage rate per trade (as decimal)
            max_position_size: Maximum position size as fraction of portfolio
            risk_free_rate: Annual risk-free rate for Sharpe ratio calculation
            compound_returns: Whether to compound returns
        """
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.max_position_size = max_position_size
        self.risk_free_rate = risk_free_rate
        self.compound_returns = compound_returns
        
        # Portfolio state
        self.cash = initial_capital
        self.positions = {}  # symbol -> Position
        self.portfolio_value = initial_capital
        self.portfolio_history = []
        
        # Trade tracking
        self.trades = []
        self.trade_history = pd.DataFrame()
        
        # Performance tracking
        self.equity_curve = pd.Series(dtype=float)
        self.returns = pd.Series(dtype=float)
        self.drawdowns = pd.Series(dtype=float)
        
        # Strategy tracking
        self.strategy_performance = {}
        
    def reset(self):
        """Reset backtesting engine to initial state."""
        self.cash = self.initial_capital
        self.positions = {}
        self.portfolio_value = self.initial_capital
        self.portfolio_history = []
        self.trades = []
        self.trade_history = pd.DataFrame()
        self.equity_curve = pd.Series(dtype=float)
        self.returns = pd.Series(dtype=float)
        self.drawdowns = pd.Series(dtype=float)
        self.strategy_performance = {}
        
        logger.info("Backtesting engine reset to initial state")
    
    def calculate_position_size(self, 
                              current_price: float, 
                              signal_strength: float = 1.0,
                              volatility_adj: bool = True,
                              atr_value: Optional[float] = None) -> float:
        """
        Calculate optimal position size based on risk management rules.
        
        Args:
            current_price: Current price of the asset
            signal_strength: Strength of the trading signal (0-1)
            volatility_adj: Whether to adjust for volatility
            atr_value: Average True Range for volatility adjustment
            
        Returns:
            Position size in base currency units
        """
        # Base position size as percentage of portfolio
        max_position_value = self.portfolio_value * self.max_position_size
        
        # Adjust for signal strength
        adjusted_position_value = max_position_value * signal_strength
        
        # Volatility adjustment using ATR
        if volatility_adj and atr_value is not None:
            # Reduce position size for high volatility assets
            volatility_ratio = atr_value / current_price
            volatility_multiplier = max(0.5, 1.0 - volatility_ratio)
            adjusted_position_value *= volatility_multiplier
        
        # Convert to quantity
        quantity = adjusted_position_value / current_price
        
        # Ensure we have enough cash
        total_cost = quantity * current_price * (1 + self.commission_rate + self.slippage_rate)
        if total_cost > self.cash:
            quantity = self.cash / (current_price * (1 + self.commission_rate + self.slippage_rate))
        
        return max(0, quantity)
    
    def execute_trade(self,
                     timestamp: datetime,
                     symbol: str,
                     side: str,
                     quantity: float,
                     price: float,
                     strategy_name: str = "Unknown") -> bool:
        """
        Execute a trade with realistic transaction costs.
        
        Args:
            timestamp: Trade execution timestamp
            symbol: Trading symbol
            side: 'buy' or 'sell'
            quantity: Quantity to trade
            price: Execution price
            strategy_name: Name of the strategy generating the trade
            
        Returns:
            True if trade executed successfully, False otherwise
        """
        if quantity <= 0:
            return False
        
        # Calculate costs
        commission = quantity * price * self.commission_rate
        slippage = quantity * price * self.slippage_rate
        
        if side == 'buy':
            total_cost = quantity * price + commission + slippage
            
            # Check if we have enough cash
            if total_cost > self.cash:
                logger.warning(f"Insufficient cash for {side} order: {total_cost:.2f} > {self.cash:.2f}")
                return False
            
            # Execute buy
            self.cash -= total_cost
            
            if symbol in self.positions:
                # Add to existing position
                existing_pos = self.positions[symbol]
                total_quantity = existing_pos.quantity + quantity
                weighted_price = ((existing_pos.quantity * existing_pos.entry_price) + 
                                (quantity * price)) / total_quantity
                
                self.positions[symbol] = Position(
                    symbol=symbol,
                    quantity=total_quantity,
                    entry_price=weighted_price,
                    entry_time=existing_pos.entry_time,
                    current_price=price,
                    unrealized_pnl=0
                )
            else:
                # Create new position
                self.positions[symbol] = Position(
                    symbol=symbol,
                    quantity=quantity,
                    entry_price=price,
                    entry_time=timestamp,
                    current_price=price,
                    unrealized_pnl=0
                )
        
        elif side == 'sell':
            # Check if we have the position to sell
            if symbol not in self.positions or self.positions[symbol].quantity < quantity:
                logger.warning(f"Insufficient position for {side} order: {symbol}")
                return False
            
            # Execute sell
            gross_proceeds = quantity * price
            net_proceeds = gross_proceeds - commission - slippage
            self.cash += net_proceeds
            
            # Update position
            position = self.positions[symbol]
            realized_pnl = (price - position.entry_price) * quantity
            
            position.quantity -= quantity
            position.realized_pnl += realized_pnl
            
            # Remove position if quantity is zero
            if position.quantity <= 0:
                del self.positions[symbol]
        
        # Record trade
        trade = Trade(
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            commission=commission,
            slippage=slippage,
            total_cost=total_cost if side == 'buy' else -net_proceeds,
            strategy_name=strategy_name
        )
        
        self.trades.append(trade)
        
        logger.debug(f"Executed {side} trade: {quantity:.4f} {symbol} @ {price:.4f}")
        return True
    
    def update_portfolio_value(self, current_prices: Dict[str, float], timestamp: datetime):
        """
        Update portfolio value based on current market prices.
        
        Args:
            current_prices: Dictionary of symbol -> current price
            timestamp: Current timestamp
        """
        portfolio_value = self.cash
        
        # Update positions with current prices
        for symbol, position in self.positions.items():
            if symbol in current_prices:
                current_price = current_prices[symbol]
                position.current_price = current_price
                position.unrealized_pnl = (current_price - position.entry_price) * position.quantity
                portfolio_value += position.quantity * current_price
            else:
                # Use last known price if current price not available
                portfolio_value += position.quantity * position.current_price
        
        self.portfolio_value = portfolio_value
        self.equity_curve.loc[timestamp] = portfolio_value
        
        # Calculate returns
        if len(self.equity_curve) > 1:
            prev_value = self.equity_curve.iloc[-2]
            if self.compound_returns:
                return_pct = (portfolio_value / prev_value) - 1
            else:
                return_pct = (portfolio_value - prev_value) / self.initial_capital
            
            self.returns.loc[timestamp] = return_pct
        
        # Track portfolio history
        self.portfolio_history.append({
            'timestamp': timestamp,
            'portfolio_value': portfolio_value,
            'cash': self.cash,
            'positions_value': portfolio_value - self.cash,
            'num_positions': len(self.positions)
        })
    
    def run_backtest(self,
                    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
                    strategy: BaseStrategy,
                    start_date: Optional[datetime] = None,
                    end_date: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Run backtesting for a strategy on given data.
        
        Args:
            data: OHLCV data (DataFrame for single asset, Dict for multiple assets)
            strategy: Trading strategy to backtest
            start_date: Start date for backtesting
            end_date: End date for backtesting
            
        Returns:
            Dictionary with backtesting results
        """
        logger.info(f"Starting backtest for {strategy.name}")
        
        # Reset engine
        self.reset()
        
        # Handle single asset vs multiple assets
        if isinstance(data, pd.DataFrame):
            # Single asset - try to get symbol name from DataFrame attributes or use default
            if hasattr(data, 'symbol') and isinstance(data.symbol, str):
                symbol = data.symbol
            elif 'symbol' in data.columns and len(data) > 0:
                symbol = str(data['symbol'].iloc[0])
            else:
                symbol = 'BTCUSDT'  # Default symbol for single asset backtesting
            data_dict = {symbol: data}
        else:
            # Multiple assets
            data_dict = data
        
        # Filter by date range if specified
        if start_date or end_date:
            for symbol in data_dict:
                df = data_dict[symbol]
                if start_date:
                    df = df[df.index >= start_date]
                if end_date:
                    df = df[df.index <= end_date]
                data_dict[symbol] = df
        
        # Get all unique timestamps
        all_timestamps = set()
        for df in data_dict.values():
            all_timestamps.update(df.index)
        all_timestamps = sorted(list(all_timestamps))
        
        if not all_timestamps:
            raise ValueError("No data available for backtesting")
        
        logger.info(f"Backtesting from {all_timestamps[0]} to {all_timestamps[-1]}")
        logger.info(f"Total periods: {len(all_timestamps)}")
        
        # Process each timestamp
        for i, timestamp in enumerate(all_timestamps):
            current_prices = {}
            
            # Get current prices for all symbols
            for symbol, df in data_dict.items():
                if timestamp in df.index:
                    current_prices[symbol] = df.loc[timestamp, 'close']
                elif len(df) > 0:
                    # Use last available price
                    latest_data = df[df.index <= timestamp]
                    if not latest_data.empty:
                        current_prices[symbol] = latest_data.iloc[-1]['close']
            
            # Update portfolio value
            self.update_portfolio_value(current_prices, timestamp)
            
            # Generate signals for each asset
            for symbol, df in data_dict.items():
                if timestamp not in df.index:
                    continue
                
                # Get data up to current timestamp for signal generation
                historical_data = df[df.index <= timestamp]
                if len(historical_data) < 50:  # Need minimum data for indicators
                    continue
                
                try:
                    # Generate signals
                    signals = strategy.generate_signals(historical_data.tail(200))  # Use last 200 periods
                    
                    if signals.empty or timestamp not in signals.index:
                        continue
                    
                    signal = signals.loc[timestamp]
                    current_price = current_prices[symbol]
                    
                    # Execute trades based on signals
                    if signal == Signal.BUY.value:
                        # Calculate position size
                        quantity = self.calculate_position_size(current_price)
                        
                        if quantity > 0:
                            self.execute_trade(
                                timestamp=timestamp,
                                symbol=symbol,
                                side='buy',
                                quantity=quantity,
                                price=current_price,
                                strategy_name=strategy.name
                            )
                    
                    elif signal == Signal.SELL.value:
                        # Sell existing position if any
                        if symbol in self.positions:
                            quantity = self.positions[symbol].quantity
                            
                            if quantity > 0:
                                self.execute_trade(
                                    timestamp=timestamp,
                                    symbol=symbol,
                                    side='sell',
                                    quantity=quantity,
                                    price=current_price,
                                    strategy_name=strategy.name
                                )
                
                except Exception as e:
                    logger.error(f"Error processing {symbol} at {timestamp}: {e}")
                    continue
            
            # Progress logging
            if i % 1000 == 0 or i == len(all_timestamps) - 1:
                progress = (i + 1) / len(all_timestamps) * 100
                logger.info(f"Backtest progress: {progress:.1f}% ({i+1}/{len(all_timestamps)})")
        
        # Create trade history DataFrame
        if self.trades:
            self.trade_history = pd.DataFrame([
                {
                    'timestamp': trade.timestamp,
                    'symbol': trade.symbol,
                    'side': trade.side,
                    'quantity': trade.quantity,
                    'price': trade.price,
                    'commission': trade.commission,
                    'slippage': trade.slippage,
                    'total_cost': trade.total_cost,
                    'strategy': trade.strategy_name
                }
                for trade in self.trades
            ])
            self.trade_history.set_index('timestamp', inplace=True)
        
        # Calculate performance metrics
        performance_metrics = self.calculate_performance_metrics()
        
        logger.info(f"Backtest completed. Final portfolio value: ${self.portfolio_value:,.2f}")
        logger.info(f"Total return: {performance_metrics.get('total_return', 0)*100:.2f}%")
        logger.info(f"Total trades: {len(self.trades)}")
        
        return {
            'performance_metrics': performance_metrics,
            'equity_curve': self.equity_curve,
            'trade_history': self.trade_history,
            'portfolio_history': pd.DataFrame(self.portfolio_history),
            'final_positions': dict(self.positions),
            'strategy_name': strategy.name
        }
    
    def calculate_performance_metrics(self) -> Dict[str, float]:
        """Calculate comprehensive performance metrics."""
        if self.equity_curve.empty:
            return {}
        
        # Basic returns
        total_return = (self.portfolio_value / self.initial_capital) - 1
        
        if len(self.returns) == 0:
            return {'total_return': total_return}
        
        # Annual return (assuming daily data)
        periods_per_year = 365
        num_periods = len(self.returns)
        years = num_periods / periods_per_year
        
        if years > 0:
            annualized_return = (1 + total_return) ** (1 / years) - 1
        else:
            annualized_return = 0
        
        # Volatility
        returns_std = self.returns.std()
        annualized_volatility = returns_std * np.sqrt(periods_per_year)
        
        # Sharpe ratio
        excess_returns = self.returns - (self.risk_free_rate / periods_per_year)
        if excess_returns.std() != 0:
            sharpe_ratio = excess_returns.mean() / excess_returns.std() * np.sqrt(periods_per_year)
        else:
            sharpe_ratio = 0
        
        # Sortino ratio (downside deviation)
        downside_returns = self.returns[self.returns < 0]
        if len(downside_returns) > 0:
            downside_deviation = downside_returns.std() * np.sqrt(periods_per_year)
            if downside_deviation != 0:
                sortino_ratio = (annualized_return - self.risk_free_rate) / downside_deviation
            else:
                sortino_ratio = float('inf')
        else:
            sortino_ratio = float('inf')
        
        # Maximum drawdown
        rolling_max = self.equity_curve.expanding().max()
        drawdown = (self.equity_curve - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # Calmar ratio
        if max_drawdown != 0:
            calmar_ratio = annualized_return / abs(max_drawdown)
        else:
            calmar_ratio = float('inf')
        
        # Win rate
        if len(self.trades) > 0:
            profitable_trades = sum(1 for trade in self.trades 
                                  if trade.side == 'sell' and 
                                  (trade.price * trade.quantity - trade.total_cost) > 0)
            total_closed_trades = sum(1 for trade in self.trades if trade.side == 'sell')
            win_rate = profitable_trades / total_closed_trades if total_closed_trades > 0 else 0
        else:
            win_rate = 0
        
        # Profit factor
        gross_profit = sum(max(0, trade.price * trade.quantity - trade.total_cost) 
                          for trade in self.trades if trade.side == 'sell')
        gross_loss = sum(min(0, trade.price * trade.quantity - trade.total_cost) 
                        for trade in self.trades if trade.side == 'sell')
        
        if gross_loss != 0:
            profit_factor = abs(gross_profit / gross_loss)
        else:
            profit_factor = float('inf') if gross_profit > 0 else 0
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_trades': len(self.trades),
            'final_portfolio_value': self.portfolio_value,
            'gross_profit': gross_profit,
            'gross_loss': gross_loss
        }
    
    def compare_strategies(self,
                          data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
                          strategies: List[BaseStrategy],
                          **kwargs) -> pd.DataFrame:
        """
        Compare multiple strategies on the same data.
        
        Args:
            data: OHLCV data
            strategies: List of strategies to compare
            **kwargs: Additional arguments for run_backtest
            
        Returns:
            DataFrame comparing strategy performance
        """
        results = []
        
        for strategy in strategies:
            logger.info(f"Running backtest for {strategy.name}")
            
            try:
                result = self.run_backtest(data, strategy, **kwargs)
                metrics = result['performance_metrics']
                metrics['strategy_name'] = strategy.name
                results.append(metrics)
                
            except Exception as e:
                logger.error(f"Error backtesting {strategy.name}: {e}")
                # Add default metrics for failed strategy
                results.append({
                    'strategy_name': strategy.name,
                    'total_return': 0,
                    'error': str(e)
                })
        
        comparison_df = pd.DataFrame(results)
        if not comparison_df.empty:
            comparison_df.set_index('strategy_name', inplace=True)
        
        return comparison_df