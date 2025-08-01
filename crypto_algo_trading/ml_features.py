"""
Feature Engineering Module for ML-based Crypto Trading

This module provides comprehensive feature engineering for cryptocurrency trading,
including technical indicators, price patterns, statistical features, and time-based features.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from .indicators import TechnicalIndicators

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Feature engineering class for cryptocurrency trading data.
    
    Provides methods to extract and engineer features from OHLCV data
    for machine learning models.
    """
    
    def __init__(self, 
                 lookback_periods: List[int] = [5, 10, 20, 50],
                 target_periods: List[int] = [1, 3, 7],
                 scale_features: bool = True,
                 scaler_type: str = 'standard'):
        """
        Initialize feature engineer.
        
        Args:
            lookback_periods: Periods for rolling statistics and indicators
            target_periods: Forward-looking periods for target creation
            scale_features: Whether to scale features
            scaler_type: Type of scaler ('standard' or 'minmax')
        """
        self.lookback_periods = lookback_periods
        self.target_periods = target_periods
        self.scale_features = scale_features
        self.scaler_type = scaler_type
        self.scaler = None
        self.feature_names = []
        
        if scale_features:
            if scaler_type == 'standard':
                self.scaler = StandardScaler()
            elif scaler_type == 'minmax':
                self.scaler = MinMaxScaler()
            else:
                raise ValueError(f"Unknown scaler type: {scaler_type}")
    
    def create_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create price-based features."""
        features = pd.DataFrame(index=df.index)
        
        # Basic price features
        features['price_change'] = df['close'].pct_change()
        features['high_low_ratio'] = df['high'] / df['low']
        features['open_close_ratio'] = df['open'] / df['close']
        features['volume_price_trend'] = df['volume'] * df['close'].pct_change()
        
        # Price position within daily range
        features['price_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        
        # Gap features
        features['gap_up'] = (df['open'] > df['close'].shift(1)).astype(int)
        features['gap_down'] = (df['open'] < df['close'].shift(1)).astype(int)
        features['gap_size'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)
        
        # Volatility features
        for period in self.lookback_periods:
            if period <= len(df):
                # Price volatility
                features[f'volatility_{period}'] = df['close'].pct_change().rolling(period).std()
                
                # High-Low volatility
                features[f'hl_volatility_{period}'] = ((df['high'] - df['low']) / df['close']).rolling(period).mean()
                
                # Volume volatility
                features[f'volume_volatility_{period}'] = df['volume'].pct_change().rolling(period).std()
        
        return features
    
    def create_technical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create technical indicator features."""
        features = pd.DataFrame(index=df.index)
        indicators = TechnicalIndicators(df)
        
        # Moving averages
        for period in self.lookback_periods:
            if period <= len(df):
                sma = indicators.sma(period)
                ema = indicators.ema(period)
                
                features[f'sma_{period}'] = sma
                features[f'ema_{period}'] = ema
                features[f'price_sma_ratio_{period}'] = df['close'] / sma
                features[f'price_ema_ratio_{period}'] = df['close'] / ema
                features[f'sma_ema_diff_{period}'] = (sma - ema) / df['close']
        
        # RSI
        for period in [14, 21, 28]:
            if period <= len(df):
                rsi = indicators.rsi(period)
                features[f'rsi_{period}'] = rsi
                features[f'rsi_oversold_{period}'] = (rsi < 30).astype(int)
                features[f'rsi_overbought_{period}'] = (rsi > 70).astype(int)
        
        # MACD
        try:
            macd, macd_signal, macd_hist = indicators.macd()
            features['macd'] = macd
            features['macd_signal'] = macd_signal
            features['macd_histogram'] = macd_hist
            features['macd_above_signal'] = (macd > macd_signal).astype(int)
            features['macd_histogram_positive'] = (macd_hist > 0).astype(int)
        except Exception as e:
            logger.warning(f"Error calculating MACD: {e}")
        
        # Bollinger Bands
        try:
            bb_upper, bb_middle, bb_lower = indicators.bbands()
            features['bb_upper'] = bb_upper
            features['bb_middle'] = bb_middle
            features['bb_lower'] = bb_lower
            features['bb_width'] = (bb_upper - bb_lower) / bb_middle
            features['bb_position'] = (df['close'] - bb_lower) / (bb_upper - bb_lower)
            features['bb_squeeze'] = (features['bb_width'] < features['bb_width'].rolling(20).mean()).astype(int)
        except Exception as e:
            logger.warning(f"Error calculating Bollinger Bands: {e}")
        
        # Volume indicators
        try:
            # On-Balance Volume
            obv = indicators.obv()
            features['obv'] = obv
            features['obv_sma'] = obv.rolling(20).mean()
            features['obv_above_sma'] = (obv > features['obv_sma']).astype(int)
        except Exception as e:
            logger.warning(f"Error calculating OBV: {e}")
        
        return features
    
    def create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create statistical features."""
        features = pd.DataFrame(index=df.index)
        
        for period in self.lookback_periods:
            if period <= len(df):
                # Price statistics
                price_roll = df['close'].rolling(period)
                features[f'price_mean_{period}'] = price_roll.mean()
                features[f'price_std_{period}'] = price_roll.std()
                features[f'price_skew_{period}'] = price_roll.skew()
                features[f'price_kurt_{period}'] = price_roll.kurt()
                features[f'price_max_{period}'] = price_roll.max()
                features[f'price_min_{period}'] = price_roll.min()
                features[f'price_median_{period}'] = price_roll.median()
                
                # Price percentiles
                features[f'price_percentile_25_{period}'] = price_roll.quantile(0.25)
                features[f'price_percentile_75_{period}'] = price_roll.quantile(0.75)
                
                # Volume statistics
                volume_roll = df['volume'].rolling(period)
                features[f'volume_mean_{period}'] = volume_roll.mean()
                features[f'volume_std_{period}'] = volume_roll.std()
                features[f'volume_ratio_{period}'] = df['volume'] / features[f'volume_mean_{period}']
        
        return features
    
    def create_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create momentum-based features."""
        features = pd.DataFrame(index=df.index)
        
        for period in self.lookback_periods:
            if period <= len(df):
                # Price momentum
                features[f'momentum_{period}'] = df['close'].pct_change(period)
                features[f'roc_{period}'] = (df['close'] - df['close'].shift(period)) / df['close'].shift(period)
                
                # Momentum acceleration
                features[f'momentum_accel_{period}'] = features[f'momentum_{period}'].diff()
                
                # Relative strength
                up_moves = df['close'].diff().clip(lower=0)
                down_moves = -df['close'].diff().clip(upper=0)
                rs = up_moves.rolling(period).mean() / down_moves.rolling(period).mean()
                features[f'rs_{period}'] = rs
        
        # Williams %R
        for period in [14, 21]:
            if period <= len(df):
                try:
                    williams_r = indicators.williams_r(period)
                    features[f'williams_r_{period}'] = williams_r
                    features[f'williams_r_oversold_{period}'] = (williams_r < -80).astype(int)
                    features[f'williams_r_overbought_{period}'] = (williams_r > -20).astype(int)
                except Exception as e:
                    logger.warning(f"Error calculating Williams %R: {e}")
        
        return features
    
    def create_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create candlestick pattern features."""
        features = pd.DataFrame(index=df.index)
        
        # Basic candlestick features
        body_size = abs(df['close'] - df['open'])
        candle_range = df['high'] - df['low']
        upper_shadow = df['high'] - np.maximum(df['open'], df['close'])
        lower_shadow = np.minimum(df['open'], df['close']) - df['low']
        
        features['body_size'] = body_size / df['close']
        features['upper_shadow'] = upper_shadow / df['close']
        features['lower_shadow'] = lower_shadow / df['close']
        features['body_ratio'] = body_size / candle_range
        
        # Candlestick patterns
        features['bullish_candle'] = (df['close'] > df['open']).astype(int)
        features['bearish_candle'] = (df['close'] < df['open']).astype(int)
        features['doji'] = (body_size / candle_range < 0.1).astype(int)
        features['hammer'] = ((lower_shadow > body_size * 2) & (upper_shadow < body_size)).astype(int)
        features['shooting_star'] = ((upper_shadow > body_size * 2) & (lower_shadow < body_size)).astype(int)
        
        # Consecutive patterns
        for period in [2, 3, 4]:
            features[f'consecutive_bullish_{period}'] = (
                features['bullish_candle'].rolling(period).sum() == period
            ).astype(int)
            features[f'consecutive_bearish_{period}'] = (
                features['bearish_candle'].rolling(period).sum() == period
            ).astype(int)
        
        return features
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features."""
        features = pd.DataFrame(index=df.index)
        
        # Extract datetime components if index is datetime
        if isinstance(df.index, pd.DatetimeIndex):
            features['hour'] = df.index.hour
            features['day_of_week'] = df.index.dayofweek
            features['day_of_month'] = df.index.day
            features['month'] = df.index.month
            features['quarter'] = df.index.quarter
            
            # Cyclical encoding for time features
            features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
            features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
            features['day_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
            features['day_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
            features['month_sin'] = np.sin(2 * np.pi * features['month'] / 12)
            features['month_cos'] = np.cos(2 * np.pi * features['month'] / 12)
            
            # Market session indicators (assuming UTC timezone)
            features['asian_session'] = ((features['hour'] >= 0) & (features['hour'] < 8)).astype(int)
            features['european_session'] = ((features['hour'] >= 8) & (features['hour'] < 16)).astype(int)
            features['american_session'] = ((features['hour'] >= 16) & (features['hour'] < 24)).astype(int)
            
            # Weekend indicator
            features['weekend'] = (features['day_of_week'] >= 5).astype(int)
        
        return features
    
    def create_targets(self, df: pd.DataFrame, target_type: str = 'classification') -> pd.DataFrame:
        """
        Create target variables for machine learning.
        
        Args:
            df: OHLCV DataFrame
            target_type: 'classification' for buy/sell/hold or 'regression' for returns
        
        Returns:
            DataFrame with target variables
        """
        targets = pd.DataFrame(index=df.index)
        
        for period in self.target_periods:
            # Future returns
            future_return = df['close'].shift(-period) / df['close'] - 1
            targets[f'return_{period}d'] = future_return
            
            if target_type == 'classification':
                # Classification targets (buy/sell/hold)
                # Thresholds for buy/sell signals
                buy_threshold = 0.02  # 2% gain
                sell_threshold = -0.02  # 2% loss
                
                targets[f'target_{period}d'] = 0  # Hold
                targets.loc[future_return > buy_threshold, f'target_{period}d'] = 1  # Buy
                targets.loc[future_return < sell_threshold, f'target_{period}d'] = -1  # Sell
                
                # Multi-class classification (more granular)
                targets[f'target_multiclass_{period}d'] = 2  # Hold
                targets.loc[future_return > 0.05, f'target_multiclass_{period}d'] = 4  # Strong Buy
                targets.loc[(future_return > 0.02) & (future_return <= 0.05), f'target_multiclass_{period}d'] = 3  # Buy
                targets.loc[(future_return > -0.02) & (future_return <= 0.02), f'target_multiclass_{period}d'] = 2  # Hold
                targets.loc[(future_return > -0.05) & (future_return <= -0.02), f'target_multiclass_{period}d'] = 1  # Sell
                targets.loc[future_return <= -0.05, f'target_multiclass_{period}d'] = 0  # Strong Sell
        
        return targets
    
    def engineer_features(self, df: pd.DataFrame, create_targets: bool = True, 
                         target_type: str = 'classification') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Engineer all features from OHLCV data.
        
        Args:
            df: OHLCV DataFrame
            create_targets: Whether to create target variables
            target_type: Type of targets ('classification' or 'regression')
        
        Returns:
            Tuple of (features_df, targets_df)
        """
        logger.info("Starting feature engineering...")
        
        feature_dfs = []
        
        # Create different types of features
        logger.info("Creating price features...")
        price_features = self.create_price_features(df)
        feature_dfs.append(price_features)
        
        logger.info("Creating technical indicator features...")
        technical_features = self.create_technical_features(df)
        feature_dfs.append(technical_features)
        
        logger.info("Creating statistical features...")
        statistical_features = self.create_statistical_features(df)
        feature_dfs.append(statistical_features)
        
        logger.info("Creating momentum features...")
        momentum_features = self.create_momentum_features(df)
        feature_dfs.append(momentum_features)
        
        logger.info("Creating pattern features...")
        pattern_features = self.create_pattern_features(df)
        feature_dfs.append(pattern_features)
        
        logger.info("Creating time features...")
        time_features = self.create_time_features(df)
        feature_dfs.append(time_features)
        
        # Combine all features
        features_df = pd.concat(feature_dfs, axis=1)
        
        # Remove infinite and NaN values
        features_df = features_df.replace([np.inf, -np.inf], np.nan)
        
        # Store feature names
        self.feature_names = features_df.columns.tolist()
        
        # Create targets if requested
        targets_df = None
        if create_targets:
            logger.info("Creating targets...")
            targets_df = self.create_targets(df, target_type)
        
        logger.info(f"Feature engineering completed. Created {len(features_df.columns)} features.")
        
        return features_df, targets_df
    
    def fit_scaler(self, features_df: pd.DataFrame) -> 'FeatureEngineer':
        """Fit the scaler on training data."""
        if self.scale_features and self.scaler is not None:
            # Only fit on non-NaN values
            valid_data = features_df.dropna()
            if len(valid_data) > 0:
                self.scaler.fit(valid_data)
                logger.info(f"Fitted {self.scaler_type} scaler on {len(valid_data)} samples")
        return self
    
    def transform_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Transform features using fitted scaler."""
        if self.scale_features and self.scaler is not None:
            # Transform only non-NaN values
            scaled_df = features_df.copy()
            valid_mask = ~features_df.isna().any(axis=1)
            
            if valid_mask.sum() > 0:
                scaled_df.loc[valid_mask] = self.scaler.transform(features_df.loc[valid_mask])
                logger.info(f"Scaled {valid_mask.sum()} samples using {self.scaler_type} scaler")
            
            return scaled_df
        return features_df
    
    def fit_transform_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Fit scaler and transform features in one step."""
        self.fit_scaler(features_df)
        return self.transform_features(features_df)
    
    def get_feature_importance_names(self) -> List[str]:
        """Get list of feature names for importance analysis."""
        return self.feature_names.copy()
    
    def prepare_sequences(self, features_df: pd.DataFrame, targets_df: pd.DataFrame = None, 
                         sequence_length: int = 30) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequences for LSTM/RNN models.
        
        Args:
            features_df: Features DataFrame
            targets_df: Targets DataFrame
            sequence_length: Length of sequences
        
        Returns:
            Tuple of (X_sequences, y_sequences)
        """
        # Drop NaN values
        if targets_df is not None:
            combined_df = pd.concat([features_df, targets_df], axis=1).dropna()
            features_clean = combined_df[features_df.columns]
            targets_clean = combined_df[targets_df.columns]
        else:
            features_clean = features_df.dropna()
            targets_clean = None
        
        # Create sequences
        X_sequences = []
        y_sequences = []
        
        for i in range(sequence_length, len(features_clean)):
            X_sequences.append(features_clean.iloc[i-sequence_length:i].values)
            if targets_clean is not None:
                y_sequences.append(targets_clean.iloc[i].values)
        
        X_sequences = np.array(X_sequences)
        y_sequences = np.array(y_sequences) if y_sequences else None
        
        logger.info(f"Created {len(X_sequences)} sequences of length {sequence_length}")
        
        return X_sequences, y_sequences