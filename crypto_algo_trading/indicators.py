"""
Technical Indicators Module for Crypto Algorithmic Trading

This module provides comprehensive technical analysis indicators using TA-Lib and pandas-ta.
Includes trend, momentum, volatility, volume, and custom indicators for trading strategies.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import warnings
import logging

# Import libraries with fallback handling
try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False
    warnings.warn("TA-Lib not available. Some indicators may not work.")

try:
    import pandas_ta as ta
    PANDAS_TA_AVAILABLE = True
except ImportError:
    PANDAS_TA_AVAILABLE = False
    warnings.warn("pandas-ta not available. Some indicators may not work.")

logger = logging.getLogger(__name__)


class TechnicalIndicators:
    """
    Comprehensive technical indicators calculator for cryptocurrency trading.
    
    Provides a unified interface for calculating various technical indicators
    using TA-Lib and pandas-ta libraries with fallback implementations.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize with OHLCV DataFrame.
        
        Args:
            df: DataFrame with OHLCV data (open, high, low, close, volume)
        """
        self.df = df.copy()
        self._validate_dataframe()
        
        # Extract OHLCV arrays for TA-Lib (if available)
        # Always set these as Series for consistency
        self.open = self.df['open']
        self.high = self.df['high']
        self.low = self.df['low']
        self.close = self.df['close']
        self.volume = self.df['volume']
    
    def _validate_dataframe(self):
        """Validate that DataFrame has required OHLCV columns."""
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        if self.df.empty:
            raise ValueError("DataFrame is empty")
    
    # =============================================================================
    # TREND INDICATORS
    # =============================================================================
    
    def sma(self, period: int = 20, column: str = 'close') -> pd.Series:
        """Simple Moving Average"""
        if period <= 0:
            raise ValueError(f"Period must be positive, got {period}")
        if period > len(self.df):
            return pd.Series(np.nan, index=self.df.index, name=f'SMA_{period}')
            
        if TALIB_AVAILABLE and column == 'close':
            result = talib.SMA(self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'SMA_{period}')
        else:
            return self.df[column].rolling(window=period).mean().rename(f'SMA_{period}')
    
    def ema(self, period: int = 20, column: str = 'close') -> pd.Series:
        """Exponential Moving Average"""
        if TALIB_AVAILABLE and column == 'close':
            result = talib.EMA(self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'EMA_{period}')
        else:
            return self.df[column].ewm(span=period).mean().rename(f'EMA_{period}')
    
    def wma(self, period: int = 20, column: str = 'close') -> pd.Series:
        """Weighted Moving Average"""
        if TALIB_AVAILABLE and column == 'close':
            result = talib.WMA(self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'WMA_{period}')
        else:
            # Manual WMA calculation
            weights = np.arange(1, period + 1)
            return self.df[column].rolling(window=period).apply(
                lambda x: np.dot(x, weights) / weights.sum(), raw=True
            ).rename(f'WMA_{period}')
    
    def dema(self, period: int = 20, column: str = 'close') -> pd.Series:
        """Double Exponential Moving Average"""
        if TALIB_AVAILABLE and column == 'close':
            result = talib.DEMA(self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'DEMA_{period}')
        else:
            ema1 = self.df[column].ewm(span=period).mean()
            ema2 = ema1.ewm(span=period).mean()
            return (2 * ema1 - ema2).rename(f'DEMA_{period}')
    
    def tema(self, period: int = 20, column: str = 'close') -> pd.Series:
        """Triple Exponential Moving Average"""
        if TALIB_AVAILABLE and column == 'close':
            result = talib.TEMA(self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'TEMA_{period}')
        else:
            ema1 = self.df[column].ewm(span=period).mean()
            ema2 = ema1.ewm(span=period).mean()
            ema3 = ema2.ewm(span=period).mean()
            return (3 * ema1 - 3 * ema2 + ema3).rename(f'TEMA_{period}')
    
    def kama(self, period: int = 20, column: str = 'close') -> pd.Series:
        """Kaufman Adaptive Moving Average"""
        if TALIB_AVAILABLE and column == 'close':
            result = talib.KAMA(self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'KAMA_{period}')
        elif PANDAS_TA_AVAILABLE:
            result = ta.kama(self.df[column], length=period)
            return result.rename(f'KAMA_{period}')
        else:
            raise NotImplementedError("KAMA requires TA-Lib or pandas-ta")
    
    def adx(self, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Average Directional Movement Index"""
        if TALIB_AVAILABLE:
            adx_val = talib.ADX(self.high, self.low, self.close, timeperiod=period)
            plus_di = talib.PLUS_DI(self.high, self.low, self.close, timeperiod=period)
            minus_di = talib.MINUS_DI(self.high, self.low, self.close, timeperiod=period)
            
            return (
                pd.Series(adx_val, index=self.df.index, name=f'ADX_{period}'),
                pd.Series(plus_di, index=self.df.index, name=f'PLUS_DI_{period}'),
                pd.Series(minus_di, index=self.df.index, name=f'MINUS_DI_{period}')
            )
        elif PANDAS_TA_AVAILABLE:
            result = ta.adx(self.df['high'], self.df['low'], self.df['close'], length=period)
            return result[f'ADX_{period}'], result[f'DMP_{period}'], result[f'DMN_{period}']
        else:
            raise NotImplementedError("ADX requires TA-Lib or pandas-ta")
    
    def aroon(self, period: int = 14) -> Tuple[pd.Series, pd.Series]:
        """Aroon Indicator"""
        if TALIB_AVAILABLE:
            aroon_down, aroon_up = talib.AROON(self.high, self.low, timeperiod=period)
            return (
                pd.Series(aroon_down, index=self.df.index, name=f'AROON_DOWN_{period}'),
                pd.Series(aroon_up, index=self.df.index, name=f'AROON_UP_{period}')
            )
        elif PANDAS_TA_AVAILABLE:
            result = ta.aroon(self.df['high'], self.df['low'], length=period)
            return result[f'AROOND_{period}'], result[f'AROONU_{period}']
        else:
            raise NotImplementedError("Aroon requires TA-Lib or pandas-ta")
    
    def psar(self, acceleration: float = 0.02, maximum: float = 0.2) -> pd.Series:
        """Parabolic SAR"""
        if TALIB_AVAILABLE:
            result = talib.SAR(self.high, self.low, acceleration=acceleration, maximum=maximum)
            return pd.Series(result, index=self.df.index, name='PSAR')
        elif PANDAS_TA_AVAILABLE:
            result = ta.psar(self.df['high'], self.df['low'], af0=acceleration, max_af=maximum)
            return result[f'PSARl_{acceleration}_{maximum}'].fillna(result[f'PSARs_{acceleration}_{maximum}'])
        else:
            raise NotImplementedError("PSAR requires TA-Lib or pandas-ta")
    
    # =============================================================================
    # MOMENTUM INDICATORS
    # =============================================================================
    
    def rsi(self, period: int = 14, column: str = 'close') -> pd.Series:
        """Relative Strength Index"""
        if TALIB_AVAILABLE and column == 'close':
            result = talib.RSI(self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'RSI_{period}')
        else:
            delta = self.df[column].diff()
            gain = (delta.where(delta > 0, 0)).ewm(alpha=1/period, adjust=False).mean()
            loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/period, adjust=False).mean()
            rs = gain / loss
            return (100 - (100 / (1 + rs))).rename(f'RSI_{period}')
    
    def macd(self, fast: int = 12, slow: int = 26, signal: int = 9, column: str = 'close') -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD (Moving Average Convergence Divergence)"""
        if TALIB_AVAILABLE and column == 'close':
            macd_line, signal_line, histogram = talib.MACD(
                self.close, fastperiod=fast, slowperiod=slow, signalperiod=signal
            )
            return (
                pd.Series(macd_line, index=self.df.index, name=f'MACD_{fast}_{slow}'),
                pd.Series(signal_line, index=self.df.index, name=f'MACD_SIGNAL_{signal}'),
                pd.Series(histogram, index=self.df.index, name=f'MACD_HIST_{fast}_{slow}_{signal}')
            )
        else:
            ema_fast = self.df[column].ewm(span=fast).mean()
            ema_slow = self.df[column].ewm(span=slow).mean()
            macd_line = ema_fast - ema_slow
            signal_line = macd_line.ewm(span=signal).mean()
            histogram = macd_line - signal_line
            
            return (
                macd_line.rename(f'MACD_{fast}_{slow}'),
                signal_line.rename(f'MACD_SIGNAL_{signal}'),
                histogram.rename(f'MACD_HIST_{fast}_{slow}_{signal}')
            )
    
    def stoch(self, k_period: int = 14, d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
        """Stochastic Oscillator"""
        if TALIB_AVAILABLE:
            slowk, slowd = talib.STOCH(
                self.high, self.low, self.close,
                fastk_period=k_period, slowk_period=d_period, slowd_period=d_period
            )
            return (
                pd.Series(slowk, index=self.df.index, name=f'STOCH_K_{k_period}'),
                pd.Series(slowd, index=self.df.index, name=f'STOCH_D_{d_period}')
            )
        else:
            lowest_low = self.df['low'].rolling(window=k_period).min()
            highest_high = self.df['high'].rolling(window=k_period).max()
            k_percent = 100 * (self.df['close'] - lowest_low) / (highest_high - lowest_low)
            d_percent = k_percent.rolling(window=d_period).mean()
            
            return (
                k_percent.rename(f'STOCH_K_{k_period}'),
                d_percent.rename(f'STOCH_D_{d_period}')
            )
    
    def stoch_rsi(self, period: int = 14, k_period: int = 3, d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
        """Stochastic RSI"""
        if TALIB_AVAILABLE:
            fastk, fastd = talib.STOCHRSI(
                self.close, timeperiod=period, 
                fastk_period=k_period, fastd_period=d_period
            )
            return (
                pd.Series(fastk, index=self.df.index, name=f'STOCH_RSI_K_{period}'),
                pd.Series(fastd, index=self.df.index, name=f'STOCH_RSI_D_{period}')
            )
        else:
            rsi = self.rsi(period)
            min_rsi = rsi.rolling(window=period).min()
            max_rsi = rsi.rolling(window=period).max()
            stoch_rsi = 100 * (rsi - min_rsi) / (max_rsi - min_rsi)
            stoch_rsi_d = stoch_rsi.rolling(window=d_period).mean()
            
            return (
                stoch_rsi.rename(f'STOCH_RSI_K_{period}'),
                stoch_rsi_d.rename(f'STOCH_RSI_D_{period}')
            )
    
    def williams_r(self, period: int = 14) -> pd.Series:
        """Williams %R"""
        if TALIB_AVAILABLE:
            result = talib.WILLR(self.high, self.low, self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'WILLIAMS_R_{period}')
        else:
            highest_high = self.df['high'].rolling(window=period).max()
            lowest_low = self.df['low'].rolling(window=period).min()
            wr = -100 * (highest_high - self.df['close']) / (highest_high - lowest_low)
            return wr.rename(f'WILLIAMS_R_{period}')
    
    def cci(self, period: int = 20) -> pd.Series:
        """Commodity Channel Index"""
        if TALIB_AVAILABLE:
            result = talib.CCI(self.high, self.low, self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'CCI_{period}')
        else:
            typical_price = (self.df['high'] + self.df['low'] + self.df['close']) / 3
            sma_tp = typical_price.rolling(window=period).mean()
            mad = typical_price.rolling(window=period).apply(
                lambda x: np.mean(np.abs(x - x.mean())), raw=True
            )
            cci = (typical_price - sma_tp) / (0.015 * mad)
            return cci.rename(f'CCI_{period}')
    
    def momentum(self, period: int = 10, column: str = 'close') -> pd.Series:
        """Momentum"""
        if TALIB_AVAILABLE and column == 'close':
            result = talib.MOM(self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'MOM_{period}')
        else:
            return (self.df[column] - self.df[column].shift(period)).rename(f'MOM_{period}')
    
    def roc(self, period: int = 10, column: str = 'close') -> pd.Series:
        """Rate of Change"""
        if TALIB_AVAILABLE and column == 'close':
            result = talib.ROC(self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'ROC_{period}')
        else:
            return (self.df[column].pct_change(periods=period) * 100).rename(f'ROC_{period}')
    
    # =============================================================================
    # VOLATILITY INDICATORS
    # =============================================================================
    
    def bbands(self, period: int = 20, std_dev: float = 2.0, column: str = 'close') -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bollinger Bands"""
        if TALIB_AVAILABLE and column == 'close':
            upper, middle, lower = talib.BBANDS(
                self.close, timeperiod=period, nbdevup=std_dev, nbdevdn=std_dev
            )
            return (
                pd.Series(upper, index=self.df.index, name=f'BB_UPPER_{period}'),
                pd.Series(middle, index=self.df.index, name=f'BB_MIDDLE_{period}'),
                pd.Series(lower, index=self.df.index, name=f'BB_LOWER_{period}')
            )
        else:
            sma = self.df[column].rolling(window=period).mean()
            std = self.df[column].rolling(window=period).std()
            upper = sma + (std * std_dev)
            lower = sma - (std * std_dev)
            
            return (
                upper.rename(f'BB_UPPER_{period}'),
                sma.rename(f'BB_MIDDLE_{period}'),
                lower.rename(f'BB_LOWER_{period}')
            )
    
    def atr(self, period: int = 14) -> pd.Series:
        """Average True Range"""
        if TALIB_AVAILABLE:
            result = talib.ATR(self.high, self.low, self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'ATR_{period}')
        else:
            high_low = self.df['high'] - self.df['low']
            high_close = np.abs(self.df['high'] - self.df['close'].shift())
            low_close = np.abs(self.df['low'] - self.df['close'].shift())
            
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            return tr.rolling(window=period).mean().rename(f'ATR_{period}')
    
    def natr(self, period: int = 14) -> pd.Series:
        """Normalized Average True Range"""
        if TALIB_AVAILABLE:
            result = talib.NATR(self.high, self.low, self.close, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'NATR_{period}')
        else:
            atr = self.atr(period)
            return (100 * atr / self.df['close']).rename(f'NATR_{period}')
    
    def donchian_channels(self, period: int = 20) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Donchian Channels"""
        upper = self.df['high'].rolling(window=period).max()
        lower = self.df['low'].rolling(window=period).min()
        middle = (upper + lower) / 2
        
        return (
            upper.rename(f'DC_UPPER_{period}'),
            middle.rename(f'DC_MIDDLE_{period}'),
            lower.rename(f'DC_LOWER_{period}')
        )
    
    def keltner_channels(self, period: int = 20, multiplier: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Keltner Channels"""
        if PANDAS_TA_AVAILABLE:
            result = ta.kc(self.df['high'], self.df['low'], self.df['close'], 
                          length=period, scalar=multiplier)
            return (
                result[f'KCUe_{period}_{multiplier}'],
                result[f'KCBe_{period}_{multiplier}'],
                result[f'KCLe_{period}_{multiplier}']
            )
        else:
            middle = self.ema(period)
            atr = self.atr(period)
            upper = middle + (multiplier * atr)
            lower = middle - (multiplier * atr)
            
            return (
                upper.rename(f'KC_UPPER_{period}'),
                middle.rename(f'KC_MIDDLE_{period}'),
                lower.rename(f'KC_LOWER_{period}')
            )
    
    # =============================================================================
    # VOLUME INDICATORS
    # =============================================================================
    
    def obv(self) -> pd.Series:
        """On Balance Volume"""
        if TALIB_AVAILABLE:
            result = talib.OBV(self.close, self.volume)
            return pd.Series(result, index=self.df.index, name='OBV')
        else:
            obv = np.where(self.df['close'] > self.df['close'].shift(1), 
                          self.df['volume'],
                          np.where(self.df['close'] < self.df['close'].shift(1),
                                  -self.df['volume'], 0))
            return pd.Series(obv, index=self.df.index, name='OBV').cumsum()
    
    def ad_line(self) -> pd.Series:
        """Accumulation/Distribution Line"""
        if TALIB_AVAILABLE:
            result = talib.AD(self.high, self.low, self.close, self.volume)
            return pd.Series(result, index=self.df.index, name='AD_LINE')
        else:
            clv = ((self.df['close'] - self.df['low']) - (self.df['high'] - self.df['close'])) / (self.df['high'] - self.df['low'])
            clv = clv.fillna(0)  # Handle division by zero
            ad = (clv * self.df['volume']).cumsum()
            return ad.rename('AD_LINE')
    
    def mfi(self, period: int = 14) -> pd.Series:
        """Money Flow Index"""
        if TALIB_AVAILABLE:
            result = talib.MFI(self.high, self.low, self.close, self.volume, timeperiod=period)
            return pd.Series(result, index=self.df.index, name=f'MFI_{period}')
        else:
            typical_price = (self.df['high'] + self.df['low'] + self.df['close']) / 3
            money_flow = typical_price * self.df['volume']
            
            positive_flow = money_flow.where(typical_price > typical_price.shift(1), 0)
            negative_flow = money_flow.where(typical_price < typical_price.shift(1), 0)
            
            positive_mf = positive_flow.rolling(window=period).sum()
            negative_mf = negative_flow.rolling(window=period).sum()
            
            mfi = 100 - (100 / (1 + positive_mf / negative_mf))
            return mfi.rename(f'MFI_{period}')
    
    def vwap(self) -> pd.Series:
        """Volume Weighted Average Price"""
        if PANDAS_TA_AVAILABLE:
            # Ensure datetime index for VWAP calculation
            if isinstance(self.df.index, pd.DatetimeIndex):
                result = ta.vwap(self.df['high'], self.df['low'], self.df['close'], self.df['volume'])
                return result.rename('VWAP')
        
        # Fallback manual calculation
        typical_price = (self.df['high'] + self.df['low'] + self.df['close']) / 3
        return (typical_price * self.df['volume']).cumsum() / self.df['volume'].cumsum()
    
    # =============================================================================
    # CUSTOM INDICATORS
    # =============================================================================
    
    def squeeze_momentum(self, bb_period: int = 20, kc_period: int = 20, kc_mult: float = 1.5) -> Tuple[pd.Series, pd.Series]:
        """TTM Squeeze Momentum Indicator"""
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self.bbands(bb_period)
        
        # Keltner Channels
        kc_upper, kc_middle, kc_lower = self.keltner_channels(kc_period, kc_mult)
        
        # Squeeze condition: BB inside KC
        squeeze = (bb_lower > kc_lower) & (bb_upper < kc_upper)
        
        # Momentum calculation
        highest = self.df['high'].rolling(window=bb_period).max()
        lowest = self.df['low'].rolling(window=bb_period).min()
        m1 = (highest + lowest) / 2
        momentum = self.df['close'] - (m1.shift(bb_period//2))
        
        return squeeze.rename('SQUEEZE'), momentum.rename('SQUEEZE_MOMENTUM')
    
    def supertrend(self, period: int = 10, multiplier: float = 3.0) -> Tuple[pd.Series, pd.Series]:
        """SuperTrend Indicator"""
        if PANDAS_TA_AVAILABLE:
            result = ta.supertrend(self.df['high'], self.df['low'], self.df['close'], 
                                 length=period, multiplier=multiplier)
            return (
                result[f'SUPERT_{period}_{multiplier}'],
                result[f'SUPERTd_{period}_{multiplier}']
            )
        else:
            # Manual SuperTrend calculation
            hl2 = (self.df['high'] + self.df['low']) / 2
            atr = self.atr(period)
            
            upper_band = hl2 + (multiplier * atr)
            lower_band = hl2 - (multiplier * atr)
            
            # Initialize arrays
            supertrend = pd.Series(index=self.df.index, dtype=float)
            direction = pd.Series(index=self.df.index, dtype=int)
            
            # Calculate SuperTrend
            for i in range(1, len(self.df)):
                if self.df['close'].iloc[i] <= lower_band.iloc[i-1]:
                    supertrend.iloc[i] = lower_band.iloc[i]
                    direction.iloc[i] = 1
                elif self.df['close'].iloc[i] >= upper_band.iloc[i-1]:
                    supertrend.iloc[i] = upper_band.iloc[i]
                    direction.iloc[i] = -1
                else:
                    supertrend.iloc[i] = supertrend.iloc[i-1]
                    direction.iloc[i] = direction.iloc[i-1]
            
            return (
                supertrend.rename(f'SUPERTREND_{period}_{multiplier}'),
                direction.rename(f'SUPERTREND_DIR_{period}_{multiplier}')
            )
    
    def ichimoku(self, tenkan_period: int = 9, kijun_period: int = 26, 
                senkou_span_b_period: int = 52, displacement: int = 26) -> Dict[str, pd.Series]:
        """Ichimoku Cloud"""
        if PANDAS_TA_AVAILABLE:
            result = ta.ichimoku(self.df['high'], self.df['low'], self.df['close'],
                               tenkan=tenkan_period, kijun=kijun_period, 
                               senkou=senkou_span_b_period, offset=displacement)
            return {
                'tenkan_sen': result[0][f'ITS_{tenkan_period}'],
                'kijun_sen': result[0][f'IKS_{kijun_period}'],
                'senkou_span_a': result[0][f'ISA_{tenkan_period}'],
                'senkou_span_b': result[0][f'ISB_{kijun_period}'],
                'chikou_span': result[0][f'ICS_{kijun_period}']
            }
        else:
            # Manual Ichimoku calculation
            tenkan_sen = (self.df['high'].rolling(tenkan_period).max() + 
                         self.df['low'].rolling(tenkan_period).min()) / 2
            
            kijun_sen = (self.df['high'].rolling(kijun_period).max() + 
                        self.df['low'].rolling(kijun_period).min()) / 2
            
            senkou_span_a = ((tenkan_sen + kijun_sen) / 2).shift(displacement)
            
            senkou_span_b = ((self.df['high'].rolling(senkou_span_b_period).max() + 
                            self.df['low'].rolling(senkou_span_b_period).min()) / 2).shift(displacement)
            
            chikou_span = self.df['close'].shift(-displacement)
            
            return {
                'tenkan_sen': tenkan_sen.rename('TENKAN_SEN'),
                'kijun_sen': kijun_sen.rename('KIJUN_SEN'),
                'senkou_span_a': senkou_span_a.rename('SENKOU_SPAN_A'),
                'senkou_span_b': senkou_span_b.rename('SENKOU_SPAN_B'),
                'chikou_span': chikou_span.rename('CHIKOU_SPAN')
            }
    
    # =============================================================================
    # UTILITY METHODS
    # =============================================================================
    
    def get_all_indicators(self, **kwargs) -> pd.DataFrame:
        """
        Calculate all available indicators and return as DataFrame.
        
        Args:
            **kwargs: Optional parameters for specific indicators
            
        Returns:
            DataFrame with all calculated indicators
        """
        result_df = self.df.copy()
        
        try:
            # Trend indicators
            result_df['SMA_20'] = self.sma(20)
            result_df['SMA_50'] = self.sma(50)
            result_df['EMA_12'] = self.ema(12)
            result_df['EMA_26'] = self.ema(26)
            
            # Momentum indicators
            result_df['RSI_14'] = self.rsi(14)
            macd, macd_signal, macd_hist = self.macd()
            result_df['MACD'] = macd
            result_df['MACD_SIGNAL'] = macd_signal
            result_df['MACD_HIST'] = macd_hist
            
            stoch_k, stoch_d = self.stoch()
            result_df['STOCH_K'] = stoch_k
            result_df['STOCH_D'] = stoch_d
            
            result_df['WILLIAMS_R'] = self.williams_r()
            result_df['CCI'] = self.cci()
            
            # Volatility indicators
            bb_upper, bb_middle, bb_lower = self.bbands()
            result_df['BB_UPPER'] = bb_upper
            result_df['BB_MIDDLE'] = bb_middle
            result_df['BB_LOWER'] = bb_lower
            
            result_df['ATR'] = self.atr()
            
            # Volume indicators
            result_df['OBV'] = self.obv()
            result_df['AD_LINE'] = self.ad_line()
            result_df['MFI'] = self.mfi()
            
            # Trend indicators
            if TALIB_AVAILABLE or PANDAS_TA_AVAILABLE:
                adx_val, plus_di, minus_di = self.adx()
                result_df['ADX'] = adx_val
                result_df['PLUS_DI'] = plus_di
                result_df['MINUS_DI'] = minus_di
                
                result_df['PSAR'] = self.psar()
            
            logger.info(f"Calculated {len(result_df.columns) - len(self.df.columns)} indicators")
            
        except Exception as e:
            logger.error(f"Error calculating indicators: {e}")
            
        return result_df
    
    def normalize_indicators(self, df: pd.DataFrame, method: str = 'minmax') -> pd.DataFrame:
        """
        Normalize indicator values for machine learning.
        
        Args:
            df: DataFrame with indicators
            method: Normalization method ('minmax', 'zscore', 'robust')
            
        Returns:
            DataFrame with normalized indicators
        """
        result_df = df.copy()
        
        # Get only numeric columns (indicators)
        numeric_cols = result_df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if method == 'minmax':
                min_val = result_df[col].min()
                max_val = result_df[col].max()
                if max_val != min_val:
                    result_df[col] = (result_df[col] - min_val) / (max_val - min_val)
            
            elif method == 'zscore':
                mean_val = result_df[col].mean()
                std_val = result_df[col].std()
                if std_val != 0:
                    result_df[col] = (result_df[col] - mean_val) / std_val
            
            elif method == 'robust':
                median_val = result_df[col].median()
                mad_val = (result_df[col] - median_val).abs().median()
                if mad_val != 0:
                    result_df[col] = (result_df[col] - median_val) / mad_val
        
        return result_df