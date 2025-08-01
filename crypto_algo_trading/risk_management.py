"""
Risk Management Module for Crypto Algorithmic Trading

This module provides comprehensive risk management functionality including:
- Position sizing based on volatility and risk tolerance
- Stop-loss and take-profit management
- Portfolio-level risk controls
- Drawdown management
- Correlation-based diversification
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import logging

from .indicators import TechnicalIndicators

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Risk tolerance levels."""
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


@dataclass
class RiskParameters:
    """Risk management parameters."""
    max_portfolio_risk: float = 0.02  # 2% max portfolio risk per trade
    max_position_size: float = 0.1    # 10% max position size
    max_correlation: float = 0.7      # Max correlation between positions
    max_drawdown_limit: float = 0.15  # 15% max drawdown before reducing risk
    stop_loss_atr_multiplier: float = 2.0  # ATR multiplier for stop loss
    take_profit_ratio: float = 2.0    # Risk:reward ratio
    trailing_stop_activation: float = 0.1  # 10% profit before trailing stop
    volatility_lookback: int = 20     # Periods for volatility calculation
    risk_free_rate: float = 0.02      # Annual risk-free rate


class RiskManager:
    """
    Comprehensive risk management system for cryptocurrency trading.
    
    Handles position sizing, stop-loss management, portfolio risk controls,
    and drawdown management to protect capital and optimize risk-adjusted returns.
    """
    
    def __init__(self, 
                 risk_level: RiskLevel = RiskLevel.MODERATE,
                 initial_capital: float = 100000.0,
                 custom_params: Optional[RiskParameters] = None):
        """
        Initialize Risk Manager.
        
        Args:
            risk_level: Risk tolerance level
            initial_capital: Starting capital
            custom_params: Custom risk parameters (overrides defaults)
        """
        self.risk_level = risk_level
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        
        # Set risk parameters based on risk level
        if custom_params:
            self.params = custom_params
        else:
            self.params = self._get_default_params(risk_level)
        
        # Portfolio tracking
        self.positions = {}
        self.equity_curve = pd.Series(dtype=float)
        self.drawdown_series = pd.Series(dtype=float)
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0
        
        # Risk adjustments
        self.risk_multiplier = 1.0
        self.emergency_stop = False
        
    def _get_default_params(self, risk_level: RiskLevel) -> RiskParameters:
        """Get default risk parameters based on risk level."""
        if risk_level == RiskLevel.CONSERVATIVE:
            return RiskParameters(
                max_portfolio_risk=0.01,  # 1%
                max_position_size=0.05,   # 5%
                max_correlation=0.5,      # 50%
                max_drawdown_limit=0.10,  # 10%
                stop_loss_atr_multiplier=1.5,
                take_profit_ratio=3.0,
                trailing_stop_activation=0.05,  # 5%
                volatility_lookback=30
            )
        elif risk_level == RiskLevel.AGGRESSIVE:
            return RiskParameters(
                max_portfolio_risk=0.03,  # 3%
                max_position_size=0.15,   # 15%
                max_correlation=0.8,      # 80%
                max_drawdown_limit=0.20,  # 20%
                stop_loss_atr_multiplier=2.5,
                take_profit_ratio=1.5,
                trailing_stop_activation=0.15,  # 15%
                volatility_lookback=14
            )
        else:  # MODERATE
            return RiskParameters()
    
    def calculate_position_size(self,
                              df: pd.DataFrame,
                              entry_price: float,
                              stop_loss_price: Optional[float] = None,
                              signal_strength: float = 1.0) -> Dict[str, float]:
        """
        Calculate optimal position size based on risk management rules.
        
        Args:
            df: OHLCV DataFrame for the asset
            entry_price: Planned entry price
            stop_loss_price: Stop loss price (calculated if None)
            signal_strength: Signal strength (0-1)
            
        Returns:
            Dictionary with position sizing information
        """
        # Calculate volatility-based stop loss if not provided
        if stop_loss_price is None:
            indicators = TechnicalIndicators(df)
            atr = indicators.atr(self.params.volatility_lookback)
            current_atr = atr.iloc[-1] if not atr.empty else entry_price * 0.02
            stop_loss_price = entry_price - (current_atr * self.params.stop_loss_atr_multiplier)
        
        # Calculate risk per share
        risk_per_share = abs(entry_price - stop_loss_price)
        
        if risk_per_share == 0:
            return {
                'quantity': 0,
                'position_value': 0,
                'risk_amount': 0,
                'stop_loss_price': stop_loss_price,
                'position_size_pct': 0
            }
        
        # Calculate maximum risk amount
        max_risk_amount = self.current_capital * self.params.max_portfolio_risk
        
        # Adjust for current drawdown
        if self.current_drawdown > self.params.max_drawdown_limit:
            drawdown_adjustment = 1 - (self.current_drawdown / self.params.max_drawdown_limit)
            max_risk_amount *= max(0.1, drawdown_adjustment)  # Min 10% of normal risk
            logger.warning(f"Reducing risk due to drawdown: {drawdown_adjustment:.2%}")
        
        # Apply risk multiplier and signal strength
        adjusted_risk_amount = max_risk_amount * self.risk_multiplier * signal_strength
        
        # Calculate base quantity
        base_quantity = adjusted_risk_amount / risk_per_share
        
        # Apply position size limits
        max_position_value = self.current_capital * self.params.max_position_size
        max_quantity_by_size = max_position_value / entry_price
        
        # Take the minimum
        final_quantity = min(base_quantity, max_quantity_by_size)
        
        # Calculate final metrics
        position_value = final_quantity * entry_price
        risk_amount = final_quantity * risk_per_share
        position_size_pct = min(position_value / self.current_capital, self.params.max_position_size)
        
        return {
            'quantity': final_quantity,
            'position_value': position_value,
            'risk_amount': risk_amount,
            'stop_loss_price': stop_loss_price,
            'position_size_pct': position_size_pct,
            'risk_per_share': risk_per_share,
            'max_risk_amount': max_risk_amount
        }
    
    def calculate_stop_loss_take_profit(self,
                                      df: pd.DataFrame,
                                      entry_price: float,
                                      direction: str = 'long') -> Dict[str, float]:
        """
        Calculate stop loss and take profit levels.
        
        Args:
            df: OHLCV DataFrame
            entry_price: Entry price
            direction: 'long' or 'short'
            
        Returns:
            Dictionary with stop loss and take profit levels
        """
        indicators = TechnicalIndicators(df)
        atr = indicators.atr(self.params.volatility_lookback)
        current_atr = atr.iloc[-1] if not atr.empty else entry_price * 0.02
        
        if direction.lower() == 'long':
            # Long position
            stop_loss = entry_price - (current_atr * self.params.stop_loss_atr_multiplier)
            risk_amount = entry_price - stop_loss
            take_profit = entry_price + (risk_amount * self.params.take_profit_ratio)
            
            # Support/resistance levels
            support_level = df['low'].rolling(window=20).min().iloc[-1]
            resistance_level = df['high'].rolling(window=20).max().iloc[-1]
            
            # Adjust stop loss to support level if reasonable
            if support_level > stop_loss and (entry_price - support_level) / entry_price < 0.05:
                stop_loss = support_level * 0.995  # Just below support
            
            # Adjust take profit to resistance level if reasonable
            if resistance_level < take_profit and (resistance_level - entry_price) / entry_price > 0.02:
                take_profit = resistance_level * 0.995  # Just below resistance
        
        else:
            # Short position
            stop_loss = entry_price + (current_atr * self.params.stop_loss_atr_multiplier)
            risk_amount = stop_loss - entry_price
            take_profit = entry_price - (risk_amount * self.params.take_profit_ratio)
            
            # Support/resistance levels
            support_level = df['low'].rolling(window=20).min().iloc[-1]
            resistance_level = df['high'].rolling(window=20).max().iloc[-1]
            
            # Adjust stop loss to resistance level if reasonable
            if resistance_level < stop_loss and resistance_level > entry_price and (resistance_level - entry_price) / entry_price < 0.05:
                stop_loss = resistance_level * 1.005  # Just above resistance
            
            # Adjust take profit to support level if reasonable
            if support_level > take_profit and (entry_price - support_level) / entry_price > 0.02:
                take_profit = support_level * 1.005  # Just above support
        
        return {
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'risk_amount': abs(entry_price - stop_loss),
            'reward_amount': abs(take_profit - entry_price),
            'risk_reward_ratio': abs(take_profit - entry_price) / abs(entry_price - stop_loss),
            'atr_value': current_atr
        }
    
    def calculate_trailing_stop(self,
                              entry_price: float,
                              current_price: float,
                              direction: str = 'long',
                              trail_amount: Optional[float] = None) -> Optional[float]:
        """
        Calculate trailing stop loss level.
        
        Args:
            entry_price: Original entry price
            current_price: Current market price
            direction: 'long' or 'short'
            trail_amount: Custom trailing amount (uses ATR if None)
            
        Returns:
            Trailing stop price or None if not activated
        """
        profit_pct = abs(current_price - entry_price) / entry_price
        
        # Check if trailing stop should be activated
        if profit_pct < self.params.trailing_stop_activation:
            return None
        
        if trail_amount is None:
            # Use a percentage of the current profit
            trail_amount = (current_price - entry_price) * 0.3  # 30% of profit
        
        if direction.lower() == 'long':
            # Long position: trail below current price
            trailing_stop = current_price - abs(trail_amount)
        else:
            # Short position: trail above current price
            trailing_stop = current_price + abs(trail_amount)
        
        return trailing_stop
    
    def check_portfolio_risk(self, 
                           new_position_risk: float,
                           symbol: str,
                           correlations: Optional[Dict[str, float]] = None) -> Dict[str, any]:
        """
        Check if adding a new position violates portfolio risk limits.
        
        Args:
            new_position_risk: Risk amount of new position
            symbol: Symbol of new position
            correlations: Correlation with existing positions
            
        Returns:
            Dictionary with risk check results
        """
        current_portfolio_risk = sum(pos.get('risk_amount', 0) for pos in self.positions.values())
        total_risk_after = current_portfolio_risk + new_position_risk
        
        portfolio_risk_pct = total_risk_after / self.current_capital
        
        # Check portfolio risk limit
        portfolio_risk_ok = portfolio_risk_pct <= self.params.max_portfolio_risk * 3  # Allow 3x normal risk across portfolio
        
        # Check correlation limits
        correlation_ok = True
        max_correlation = 0.0
        
        if correlations:
            for existing_symbol, correlation in correlations.items():
                if existing_symbol in self.positions and abs(correlation) > self.params.max_correlation:
                    correlation_ok = False
                    max_correlation = max(max_correlation, abs(correlation))
        
        # Check emergency stop
        emergency_stop_triggered = self.emergency_stop or self.current_drawdown > self.params.max_drawdown_limit
        
        return {
            'approved': portfolio_risk_ok and correlation_ok and not emergency_stop_triggered,
            'portfolio_risk_pct': portfolio_risk_pct,
            'portfolio_risk_ok': portfolio_risk_ok,
            'correlation_ok': correlation_ok,
            'max_correlation': max_correlation,
            'emergency_stop': emergency_stop_triggered,
            'current_drawdown': self.current_drawdown,
            'risk_multiplier': self.risk_multiplier
        }
    
    def update_portfolio_value(self, portfolio_value: float, timestamp: pd.Timestamp):
        """
        Update current portfolio value and calculate drawdown.
        
        Args:
            portfolio_value: Current portfolio value
            timestamp: Current timestamp
        """
        self.current_capital = portfolio_value
        self.equity_curve.loc[timestamp] = portfolio_value
        
        # Calculate drawdown
        if len(self.equity_curve) > 0:
            peak = self.equity_curve.expanding().max()
            drawdown = (self.equity_curve - peak) / peak
            self.drawdown_series = drawdown
            self.current_drawdown = abs(drawdown.iloc[-1])
            self.max_drawdown = abs(drawdown.min())
            
            # Adjust risk multiplier based on drawdown
            if self.current_drawdown > self.params.max_drawdown_limit:
                # Reduce risk as drawdown increases
                self.risk_multiplier = max(0.1, 1.0 - (self.current_drawdown / self.params.max_drawdown_limit))
                
                # Activate emergency stop for extreme drawdowns
                if self.current_drawdown > self.params.max_drawdown_limit * 1.5:
                    self.emergency_stop = True
                    logger.critical(f"Emergency stop activated due to drawdown: {self.current_drawdown:.2%}")
            else:
                # Gradually increase risk multiplier as we recover
                self.risk_multiplier = min(1.0, self.risk_multiplier + 0.05)
                if self.current_drawdown < 0.02:  # Less than 2% drawdown
                    self.emergency_stop = False
    
    def calculate_portfolio_volatility(self, 
                                     returns_data: Dict[str, pd.Series],
                                     weights: Dict[str, float]) -> float:
        """
        Calculate portfolio volatility based on individual asset volatilities and correlations.
        
        Args:
            returns_data: Dictionary of symbol -> returns series
            weights: Dictionary of symbol -> portfolio weight
            
        Returns:
            Portfolio volatility (annualized)
        """
        if not returns_data or not weights:
            return 0.0
        
        # Align all return series
        symbols = list(returns_data.keys())
        returns_df = pd.DataFrame({symbol: returns_data[symbol] for symbol in symbols})
        returns_df = returns_df.dropna()
        
        if returns_df.empty:
            return 0.0
        
        # Calculate covariance matrix
        cov_matrix = returns_df.cov() * 252  # Annualized
        
        # Create weight vector
        weight_vector = np.array([weights.get(symbol, 0) for symbol in symbols])
        
        # Calculate portfolio variance
        portfolio_variance = np.dot(weight_vector.T, np.dot(cov_matrix.values, weight_vector))
        
        return np.sqrt(portfolio_variance)
    
    def calculate_var(self, 
                     returns: pd.Series, 
                     confidence_level: float = 0.05,
                     method: str = 'historical') -> float:
        """
        Calculate Value at Risk (VaR).
        
        Args:
            returns: Historical returns
            confidence_level: Confidence level (e.g., 0.05 for 95% VaR)
            method: Calculation method ('historical', 'parametric')
            
        Returns:
            VaR value
        """
        if returns.empty:
            return 0.0
        
        if method == 'historical':
            return -returns.quantile(confidence_level)
        elif method == 'parametric':
            mean_return = returns.mean()
            std_return = returns.std()
            # Assuming normal distribution
            from scipy import stats
            var = -(mean_return + std_return * stats.norm.ppf(confidence_level))
            return var
        else:
            raise ValueError(f"Unknown VaR method: {method}")
    
    def calculate_expected_shortfall(self, 
                                   returns: pd.Series, 
                                   confidence_level: float = 0.05) -> float:
        """
        Calculate Expected Shortfall (Conditional VaR).
        
        Args:
            returns: Historical returns
            confidence_level: Confidence level
            
        Returns:
            Expected Shortfall value
        """
        if returns.empty:
            return 0.0
        
        var = self.calculate_var(returns, confidence_level)
        # Expected shortfall is the mean of returns below VaR
        tail_losses = returns[returns < -var]
        
        if len(tail_losses) == 0:
            return var
        
        return -tail_losses.mean()
    
    def get_position_limits(self, symbol: str) -> Dict[str, float]:
        """
        Get position limits for a specific symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            Dictionary with position limits
        """
        return {
            'max_position_size_pct': self.params.max_position_size,
            'max_position_value': self.current_capital * self.params.max_position_size,
            'max_risk_per_trade': self.current_capital * self.params.max_portfolio_risk,
            'current_risk_multiplier': self.risk_multiplier,
            'emergency_stop_active': self.emergency_stop
        }
    
    def get_risk_metrics(self) -> Dict[str, float]:
        """Get current risk metrics."""
        if self.equity_curve.empty:
            return {}
        
        returns = self.equity_curve.pct_change().dropna()
        
        return {
            'current_drawdown': self.current_drawdown,
            'max_drawdown': self.max_drawdown,
            'risk_multiplier': self.risk_multiplier,
            'emergency_stop': self.emergency_stop,
            'portfolio_volatility': returns.std() * np.sqrt(252) if len(returns) > 1 else 0,
            'var_95': self.calculate_var(returns, 0.05),
            'expected_shortfall_95': self.calculate_expected_shortfall(returns, 0.05),
            'current_capital': self.current_capital,
            'total_return': (self.current_capital / self.initial_capital) - 1,
            'num_positions': len(self.positions)
        }
    
    def reset(self):
        """Reset risk manager to initial state."""
        self.current_capital = self.initial_capital
        self.positions = {}
        self.equity_curve = pd.Series(dtype=float)
        self.drawdown_series = pd.Series(dtype=float)
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0
        self.risk_multiplier = 1.0
        self.emergency_stop = False
        
        logger.info("Risk manager reset to initial state")