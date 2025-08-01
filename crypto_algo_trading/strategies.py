"""
Trading Strategies Module for Crypto Algorithmic Trading

This module implements various trading strategies including:
- Trend-Following (Momentum) Strategy
- Mean-Reversion (Range-Bound) Strategy  
- Breakout and Momentum Strategy
- Grid Trading Strategy
- Ensemble Strategy combining multiple approaches

Each strategy generates buy/sell/hold signals based on technical indicators
and market conditions.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from abc import ABC, abstractmethod
from enum import Enum
import logging

from .indicators import TechnicalIndicators

logger = logging.getLogger(__name__)


class Signal(Enum):
    """Trading signal enumeration."""
    BUY = 1
    SELL = -1
    HOLD = 0


class Position(Enum):
    """Position type enumeration."""
    LONG = 1
    SHORT = -1
    FLAT = 0


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.
    
    Provides common functionality and defines the interface that all
    trading strategies must implement.
    """
    
    def __init__(self, name: str):
        """
        Initialize base strategy.
        
        Args:
            name: Strategy name
        """
        self.name = name
        self.signals = pd.Series(dtype=int)
        self.positions = pd.Series(dtype=int)
        self.indicators_cache = {}
        
    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on the strategy logic.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            Series with trading signals (1=BUY, -1=SELL, 0=HOLD)
        """
        pass
    
    def calculate_positions(self, signals: pd.Series) -> pd.Series:
        """
        Convert signals to positions.
        
        Args:
            signals: Series with trading signals
            
        Returns:
            Series with positions (1=LONG, -1=SHORT, 0=FLAT)
        """
        positions = pd.Series(0, index=signals.index, name='position')
        current_position = Position.FLAT.value
        
        for i, signal in enumerate(signals):
            if signal == Signal.BUY.value and current_position != Position.LONG.value:
                current_position = Position.LONG.value
            elif signal == Signal.SELL.value and current_position != Position.SHORT.value:
                current_position = Position.SHORT.value
            
            positions.iloc[i] = current_position
        
        return positions
    
    def get_strategy_stats(self) -> Dict:
        """Get basic strategy statistics."""
        if self.signals.empty:
            return {}
        
        total_signals = len(self.signals)
        buy_signals = (self.signals == Signal.BUY.value).sum()
        sell_signals = (self.signals == Signal.SELL.value).sum()
        hold_signals = (self.signals == Signal.HOLD.value).sum()
        
        return {
            'strategy_name': self.name,
            'total_signals': total_signals,
            'buy_signals': buy_signals,
            'sell_signals': sell_signals,
            'hold_signals': hold_signals,
            'buy_percentage': (buy_signals / total_signals) * 100 if total_signals > 0 else 0,
            'sell_percentage': (sell_signals / total_signals) * 100 if total_signals > 0 else 0,
            'hold_percentage': (hold_signals / total_signals) * 100 if total_signals > 0 else 0
        }


class TrendFollowingStrategy(BaseStrategy):
    """
    Trend-Following (Momentum) Strategy
    
    This strategy aims to ride sustained market moves by buying when indicators
    show an uptrend and selling when a downtrend is detected. Uses multiple
    momentum indicators like moving average crossovers, MACD, and ADX.
    """
    
    def __init__(self, 
                 fast_ma: int = 12,
                 slow_ma: int = 26,
                 macd_fast: int = 12,
                 macd_slow: int = 26,
                 macd_signal: int = 9,
                 adx_period: int = 14,
                 adx_threshold: float = 25.0,
                 rsi_period: int = 14,
                 rsi_overbought: float = 70.0,
                 rsi_oversold: float = 30.0):
        """
        Initialize Trend-Following Strategy.
        
        Args:
            fast_ma: Fast moving average period
            slow_ma: Slow moving average period
            macd_fast: MACD fast period
            macd_slow: MACD slow period
            macd_signal: MACD signal period
            adx_period: ADX period
            adx_threshold: ADX threshold for trend strength
            rsi_period: RSI period
            rsi_overbought: RSI overbought level
            rsi_oversold: RSI oversold level
        """
        super().__init__("Trend Following Strategy")
        self.fast_ma = fast_ma
        self.slow_ma = slow_ma
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold
        self.rsi_period = rsi_period
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate trend-following signals."""
        logger.info(f"Generating signals for {self.name}")
        
        # Calculate indicators
        indicators = TechnicalIndicators(df)
        
        # Moving averages
        fast_ma = indicators.ema(self.fast_ma)
        slow_ma = indicators.ema(self.slow_ma)
        
        # MACD
        macd, macd_signal, macd_hist = indicators.macd(
            self.macd_fast, self.macd_slow, self.macd_signal
        )
        
        # ADX for trend strength
        try:
            adx, plus_di, minus_di = indicators.adx(self.adx_period)
        except NotImplementedError:
            # Fallback if ADX not available
            adx = pd.Series(self.adx_threshold + 1, index=df.index)
            plus_di = pd.Series(0, index=df.index)
            minus_di = pd.Series(0, index=df.index)
        
        # RSI for momentum confirmation
        rsi = indicators.rsi(self.rsi_period)
        
        # Initialize signals
        signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Generate buy signals
        buy_conditions = (
            (fast_ma > slow_ma) &  # Fast MA above slow MA (uptrend)
            (macd > macd_signal) &  # MACD above signal line
            (macd_hist > 0) &  # MACD histogram positive
            (adx > self.adx_threshold) &  # Strong trend
            (rsi > 50) &  # RSI above midline
            (rsi < self.rsi_overbought)  # Not overbought
        )
        
        # Generate sell signals
        sell_conditions = (
            (fast_ma < slow_ma) &  # Fast MA below slow MA (downtrend)
            (macd < macd_signal) &  # MACD below signal line
            (macd_hist < 0) &  # MACD histogram negative
            (adx > self.adx_threshold) &  # Strong trend
            (rsi < 50) &  # RSI below midline
            (rsi > self.rsi_oversold)  # Not oversold
        )
        
        # Apply conditions
        signals[buy_conditions] = Signal.BUY.value
        signals[sell_conditions] = Signal.SELL.value
        
        # Store signals and calculate positions
        self.signals = signals
        self.positions = self.calculate_positions(signals)
        
        logger.info(f"Generated {(signals == Signal.BUY.value).sum()} buy signals and "
                   f"{(signals == Signal.SELL.value).sum()} sell signals")
        
        return signals


class MeanReversionStrategy(BaseStrategy):
    """
    Mean-Reversion (Range-Bound) Strategy
    
    This strategy assumes price swings will revert toward an average.
    Buys when oversold and sells when overbought, using RSI, Bollinger Bands,
    and other oscillators to identify extremes.
    """
    
    def __init__(self,
                 rsi_period: int = 14,
                 rsi_oversold: float = 30.0,
                 rsi_overbought: float = 70.0,
                 bb_period: int = 20,
                 bb_std: float = 2.0,
                 williams_r_period: int = 14,
                 williams_r_oversold: float = -80.0,
                 williams_r_overbought: float = -20.0,
                 cci_period: int = 20,
                 cci_oversold: float = -100.0,
                 cci_overbought: float = 100.0):
        """
        Initialize Mean-Reversion Strategy.
        
        Args:
            rsi_period: RSI period
            rsi_oversold: RSI oversold threshold
            rsi_overbought: RSI overbought threshold
            bb_period: Bollinger Bands period
            bb_std: Bollinger Bands standard deviation
            williams_r_period: Williams %R period
            williams_r_oversold: Williams %R oversold threshold
            williams_r_overbought: Williams %R overbought threshold
            cci_period: CCI period
            cci_oversold: CCI oversold threshold
            cci_overbought: CCI overbought threshold
        """
        super().__init__("Mean Reversion Strategy")
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.williams_r_period = williams_r_period
        self.williams_r_oversold = williams_r_oversold
        self.williams_r_overbought = williams_r_overbought
        self.cci_period = cci_period
        self.cci_oversold = cci_oversold
        self.cci_overbought = cci_overbought
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate mean-reversion signals."""
        logger.info(f"Generating signals for {self.name}")
        
        # Calculate indicators
        indicators = TechnicalIndicators(df)
        
        # RSI
        rsi = indicators.rsi(self.rsi_period)
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = indicators.bbands(self.bb_period, self.bb_std)
        
        # Williams %R
        williams_r = indicators.williams_r(self.williams_r_period)
        
        # CCI
        cci = indicators.cci(self.cci_period)
        
        # Price relative to Bollinger Bands
        bb_position = (df['close'] - bb_lower) / (bb_upper - bb_lower)
        
        # Initialize signals
        signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Generate buy signals (oversold conditions)
        buy_conditions = (
            (rsi < self.rsi_oversold) |  # RSI oversold
            (df['close'] < bb_lower) |  # Price below lower BB
            (williams_r < self.williams_r_oversold) |  # Williams %R oversold
            (cci < self.cci_oversold) |  # CCI oversold
            (bb_position < 0.2)  # Price in lower 20% of BB range
        )
        
        # Require at least 2 oversold indicators for stronger signal
        buy_score = (
            (rsi < self.rsi_oversold).astype(int) +
            (df['close'] < bb_lower).astype(int) +
            (williams_r < self.williams_r_oversold).astype(int) +
            (cci < self.cci_oversold).astype(int)
        )
        
        # Generate sell signals (overbought conditions)
        sell_conditions = (
            (rsi > self.rsi_overbought) |  # RSI overbought
            (df['close'] > bb_upper) |  # Price above upper BB
            (williams_r > self.williams_r_overbought) |  # Williams %R overbought
            (cci > self.cci_overbought) |  # CCI overbought
            (bb_position > 0.8)  # Price in upper 20% of BB range
        )
        
        # Require at least 2 overbought indicators for stronger signal
        sell_score = (
            (rsi > self.rsi_overbought).astype(int) +
            (df['close'] > bb_upper).astype(int) +
            (williams_r > self.williams_r_overbought).astype(int) +
            (cci > self.cci_overbought).astype(int)
        )
        
        # Apply conditions with minimum score requirement
        signals[buy_score >= 2] = Signal.BUY.value
        signals[sell_score >= 2] = Signal.SELL.value
        
        # Store signals and calculate positions
        self.signals = signals
        self.positions = self.calculate_positions(signals)
        
        logger.info(f"Generated {(signals == Signal.BUY.value).sum()} buy signals and "
                   f"{(signals == Signal.SELL.value).sum()} sell signals")
        
        return signals


class BreakoutStrategy(BaseStrategy):
    """
    Breakout and Momentum Strategy
    
    This strategy seeks to profit from explosive price moves when assets escape
    consolidation ranges. Uses Donchian Channels, volatility expansion, and
    volume confirmation to identify breakouts.
    """
    
    def __init__(self,
                 donchian_period: int = 20,
                 atr_period: int = 14,
                 atr_multiplier: float = 1.5,
                 volume_ma_period: int = 20,
                 volume_multiplier: float = 1.5,
                 rsi_period: int = 14,
                 rsi_breakout_threshold: float = 60.0,
                 confirmation_periods: int = 2):
        """
        Initialize Breakout Strategy.
        
        Args:
            donchian_period: Donchian Channel period
            atr_period: ATR period for volatility
            atr_multiplier: ATR multiplier for volatility threshold
            volume_ma_period: Volume moving average period
            volume_multiplier: Volume multiplier for confirmation
            rsi_period: RSI period
            rsi_breakout_threshold: RSI threshold for momentum
            confirmation_periods: Number of periods for breakout confirmation
        """
        super().__init__("Breakout Strategy")
        self.donchian_period = donchian_period
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.volume_ma_period = volume_ma_period
        self.volume_multiplier = volume_multiplier
        self.rsi_period = rsi_period
        self.rsi_breakout_threshold = rsi_breakout_threshold
        self.confirmation_periods = confirmation_periods
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate breakout signals."""
        logger.info(f"Generating signals for {self.name}")
        
        # Calculate indicators
        indicators = TechnicalIndicators(df)
        
        # Donchian Channels
        dc_upper, dc_middle, dc_lower = indicators.donchian_channels(self.donchian_period)
        
        # ATR for volatility
        atr = indicators.atr(self.atr_period)
        atr_ma = atr.rolling(window=self.atr_period).mean()
        
        # Volume analysis
        volume_ma = df['volume'].rolling(window=self.volume_ma_period).mean()
        
        # RSI for momentum
        rsi = indicators.rsi(self.rsi_period)
        
        # Range detection (consolidation)
        range_size = (dc_upper - dc_lower) / df['close']
        range_ma = range_size.rolling(window=self.donchian_period).mean()
        is_consolidating = range_size < range_ma * 0.8
        
        # Initialize signals
        signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Upward breakout conditions
        upward_breakout = (
            (df['high'] > dc_upper.shift(1)) &  # Break above upper channel
            (df['close'] > dc_upper.shift(1)) &  # Close above upper channel
            (atr > atr_ma * self.atr_multiplier) &  # Volatility expansion
            (df['volume'] > volume_ma * self.volume_multiplier) &  # Volume confirmation
            (rsi > self.rsi_breakout_threshold) &  # Momentum confirmation
            is_consolidating.shift(self.confirmation_periods)  # Was consolidating
        )
        
        # Downward breakout conditions
        downward_breakout = (
            (df['low'] < dc_lower.shift(1)) &  # Break below lower channel
            (df['close'] < dc_lower.shift(1)) &  # Close below lower channel
            (atr > atr_ma * self.atr_multiplier) &  # Volatility expansion
            (df['volume'] > volume_ma * self.volume_multiplier) &  # Volume confirmation
            (rsi < (100 - self.rsi_breakout_threshold)) &  # Momentum confirmation
            is_consolidating.shift(self.confirmation_periods)  # Was consolidating
        )
        
        # Apply conditions
        signals[upward_breakout] = Signal.BUY.value
        signals[downward_breakout] = Signal.SELL.value
        
        # Store signals and calculate positions
        self.signals = signals
        self.positions = self.calculate_positions(signals)
        
        logger.info(f"Generated {(signals == Signal.BUY.value).sum()} buy signals and "
                   f"{(signals == Signal.SELL.value).sum()} sell signals")
        
        return signals


class GridTradingStrategy(BaseStrategy):
    """
    Grid Trading Strategy
    
    This strategy places buy and sell orders at regular price intervals around
    a base price. Profits from oscillations by buying low and selling high
    repeatedly within a defined range.
    """
    
    def __init__(self,
                 grid_levels: int = 10,
                 grid_spacing_pct: float = 2.0,
                 base_price_method: str = 'sma',
                 base_price_period: int = 20,
                 rebalance_period: int = 24,
                 stop_loss_pct: float = 10.0,
                 take_profit_pct: float = 20.0,
                 max_position_size: float = 1.0):
        """
        Initialize Grid Trading Strategy.
        
        Args:
            grid_levels: Number of grid levels above and below base price
            grid_spacing_pct: Percentage spacing between grid levels
            base_price_method: Method to calculate base price ('sma', 'ema', 'median')
            base_price_period: Period for base price calculation
            rebalance_period: Hours between grid rebalancing
            stop_loss_pct: Stop loss percentage from base price
            take_profit_pct: Take profit percentage from base price
            max_position_size: Maximum position size per grid level
        """
        super().__init__("Grid Trading Strategy")
        self.grid_levels = grid_levels
        self.grid_spacing_pct = grid_spacing_pct
        self.base_price_method = base_price_method
        self.base_price_period = base_price_period
        self.rebalance_period = rebalance_period
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_position_size = max_position_size
        
        # Grid state tracking
        self.grid_prices = {}
        self.grid_positions = {}
        self.last_rebalance = None
    
    def calculate_base_price(self, df: pd.DataFrame, indicators: TechnicalIndicators) -> pd.Series:
        """Calculate base price for grid center."""
        if self.base_price_method == 'sma':
            return indicators.sma(self.base_price_period)
        elif self.base_price_method == 'ema':
            return indicators.ema(self.base_price_period)
        elif self.base_price_method == 'median':
            return df['close'].rolling(window=self.base_price_period).median()
        else:
            return df['close']
    
    def generate_grid_levels(self, base_price: float) -> Dict[str, float]:
        """Generate grid buy and sell levels."""
        grid_levels = {}
        
        # Generate buy levels (below base price)
        for i in range(1, self.grid_levels + 1):
            level_price = base_price * (1 - (i * self.grid_spacing_pct / 100))
            grid_levels[f'buy_{i}'] = level_price
        
        # Generate sell levels (above base price)
        for i in range(1, self.grid_levels + 1):
            level_price = base_price * (1 + (i * self.grid_spacing_pct / 100))
            grid_levels[f'sell_{i}'] = level_price
        
        return grid_levels
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate grid trading signals."""
        logger.info(f"Generating signals for {self.name}")
        
        # Calculate indicators
        indicators = TechnicalIndicators(df)
        base_price = self.calculate_base_price(df, indicators)
        
        # Initialize signals
        signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Track grid state
        current_position = 0
        
        for i, (timestamp, row) in enumerate(df.iterrows()):
            current_price = row['close']
            current_base = base_price.iloc[i] if not pd.isna(base_price.iloc[i]) else current_price
            
            # Generate grid levels
            grid_levels = self.generate_grid_levels(current_base)
            
            # Check for buy signals (price hits buy levels)
            for level_key, level_price in grid_levels.items():
                if level_key.startswith('buy_') and current_price <= level_price:
                    # Check if we haven't already bought at this level
                    if current_position >= -self.grid_levels:  # Not at max short
                        signals.iloc[i] = Signal.BUY.value
                        current_position += 1
                        break
            
            # Check for sell signals (price hits sell levels)
            for level_key, level_price in grid_levels.items():
                if level_key.startswith('sell_') and current_price >= level_price:
                    # Check if we haven't already sold at this level
                    if current_position <= self.grid_levels:  # Not at max long
                        signals.iloc[i] = Signal.SELL.value
                        current_position -= 1
                        break
            
            # Stop loss condition
            if abs(current_price - current_base) / current_base > self.stop_loss_pct / 100:
                if current_price < current_base and current_position > 0:
                    signals.iloc[i] = Signal.SELL.value
                elif current_price > current_base and current_position < 0:
                    signals.iloc[i] = Signal.BUY.value
        
        # Store signals and calculate positions
        self.signals = signals
        self.positions = self.calculate_positions(signals)
        
        logger.info(f"Generated {(signals == Signal.BUY.value).sum()} buy signals and "
                   f"{(signals == Signal.SELL.value).sum()} sell signals")
        
        return signals


class EnsembleStrategy(BaseStrategy):
    """
    Ensemble Strategy
    
    This strategy combines multiple trading strategies using weighted voting
    to generate more robust trading signals. Allows for different weighting
    schemes and confidence thresholds.
    """
    
    def __init__(self,
                 strategies: List[BaseStrategy],
                 weights: Optional[List[float]] = None,
                 confidence_threshold: float = 0.6,
                 rebalance_weights: bool = True):
        """
        Initialize Ensemble Strategy.
        
        Args:
            strategies: List of strategy instances to combine
            weights: Weights for each strategy (equal if None)
            confidence_threshold: Minimum confidence for signal generation
            rebalance_weights: Whether to rebalance weights based on performance
        """
        super().__init__("Ensemble Strategy")
        
        # Validate inputs
        if not strategies:
            raise ValueError("At least one strategy must be provided")
        
        if any(w < 0 for w in (weights or [])):
            raise ValueError("Weights must be non-negative")
            
        self.strategies = strategies
        self.confidence_threshold = confidence_threshold
        self.rebalance_weights = rebalance_weights
        
        # Initialize weights
        if weights is None:
            self.weights = [1.0 / len(strategies)] * len(strategies)
        else:
            if len(weights) != len(strategies):
                raise ValueError("Number of weights must match number of strategies")
            # Normalize weights
            total_weight = sum(weights)
            if total_weight <= 0:
                raise ValueError("Sum of weights must be positive")
            self.weights = [w / total_weight for w in weights]
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate ensemble signals by combining strategy outputs."""
        logger.info(f"Generating signals for {self.name}")
        
        # Generate signals from all strategies
        strategy_signals = []
        for strategy in self.strategies:
            try:
                signals = strategy.generate_signals(df)
                strategy_signals.append(signals)
                logger.info(f"Generated signals from {strategy.name}")
            except Exception as e:
                logger.error(f"Error generating signals from {strategy.name}: {e}")
                # Use neutral signals if strategy fails
                strategy_signals.append(pd.Series(Signal.HOLD.value, index=df.index))
        
        # Combine signals using weighted voting
        ensemble_signals = pd.Series(0.0, index=df.index, name='ensemble_signal')
        
        for i, (signals, weight) in enumerate(zip(strategy_signals, self.weights)):
            ensemble_signals += signals * weight
        
        # Convert weighted signals to discrete signals based on confidence threshold
        final_signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Buy signals: positive weighted score above threshold
        buy_condition = ensemble_signals >= self.confidence_threshold
        final_signals[buy_condition] = Signal.BUY.value
        
        # Sell signals: negative weighted score below negative threshold
        sell_condition = ensemble_signals <= -self.confidence_threshold
        final_signals[sell_condition] = Signal.SELL.value
        
        # Store detailed ensemble information
        self.ensemble_scores = ensemble_signals
        self.strategy_signals = strategy_signals
        self.signals = final_signals
        self.positions = self.calculate_positions(final_signals)
        
        logger.info(f"Generated {(final_signals == Signal.BUY.value).sum()} buy signals and "
                   f"{(final_signals == Signal.SELL.value).sum()} sell signals from ensemble")
        
        return final_signals
    
    def get_strategy_contributions(self) -> pd.DataFrame:
        """Get detailed breakdown of strategy contributions."""
        if not hasattr(self, 'strategy_signals'):
            raise ValueError("Must generate signals first")
        
        contributions = pd.DataFrame(index=self.signals.index)
        
        for i, (strategy, signals, weight) in enumerate(
            zip(self.strategies, self.strategy_signals, self.weights)
        ):
            contributions[f'{strategy.name}_signal'] = signals
            contributions[f'{strategy.name}_weighted'] = signals * weight
        
        contributions['ensemble_score'] = self.ensemble_scores
        contributions['final_signal'] = self.signals
        
        return contributions
    
    def update_weights(self, performance_scores: List[float]):
        """
        Update strategy weights based on performance.
        
        Args:
            performance_scores: Performance score for each strategy
        """
        if len(performance_scores) != len(self.strategies):
            raise ValueError("Number of performance scores must match number of strategies")
        
        # Convert to positive weights using softmax
        exp_scores = np.exp(np.array(performance_scores))
        self.weights = exp_scores / exp_scores.sum()
        
        logger.info(f"Updated ensemble weights: {dict(zip([s.name for s in self.strategies], self.weights))}")
    
    def get_ensemble_stats(self) -> Dict:
        """Get ensemble-specific statistics."""
        base_stats = self.get_strategy_stats()
        
        if hasattr(self, 'ensemble_scores'):
            ensemble_stats = {
                'mean_ensemble_score': float(self.ensemble_scores.mean()),
                'std_ensemble_score': float(self.ensemble_scores.std()),
                'max_ensemble_score': float(self.ensemble_scores.max()),
                'min_ensemble_score': float(self.ensemble_scores.min()),
                'strategy_weights': dict(zip([s.name for s in self.strategies], self.weights)),
                'confidence_threshold': self.confidence_threshold
            }
            
            base_stats.update(ensemble_stats)
        
        return base_stats