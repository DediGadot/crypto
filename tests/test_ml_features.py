"""
Unit tests for ML feature engineering module.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crypto_algo_trading.ml_features import FeatureEngineer


class TestFeatureEngineer:
    """Test cases for FeatureEngineer class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample OHLCV data for testing."""
        dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
        np.random.seed(42)
        
        # Generate realistic crypto price data
        n_days = len(dates)
        base_price = 100
        returns = np.random.normal(0.001, 0.03, n_days)  # Daily returns with drift
        prices = [base_price]
        
        for ret in returns[1:]:
            prices.append(prices[-1] * (1 + ret))
        
        prices = np.array(prices)
        
        # Create OHLCV data
        df = pd.DataFrame({
            'open': prices * np.random.uniform(0.98, 1.02, n_days),
            'high': prices * np.random.uniform(1.01, 1.05, n_days),
            'low': prices * np.random.uniform(0.95, 0.99, n_days),
            'close': prices,
            'volume': np.random.uniform(1000, 10000, n_days)
        }, index=dates)
        
        # Ensure high >= open,close and low <= open,close
        df['high'] = np.maximum(df['high'], np.maximum(df['open'], df['close']))
        df['low'] = np.minimum(df['low'], np.minimum(df['open'], df['close']))
        
        return df
    
    @pytest.fixture
    def feature_engineer(self):
        """Create FeatureEngineer instance for testing."""
        return FeatureEngineer(
            lookback_periods=[5, 10, 20],
            target_periods=[1, 3],
            scale_features=True,
            scaler_type='standard'
        )
    
    def test_init(self):
        """Test FeatureEngineer initialization."""
        fe = FeatureEngineer()
        assert fe.lookback_periods == [5, 10, 20, 50]
        assert fe.target_periods == [1, 3, 7]
        assert fe.scale_features is True
        assert fe.scaler_type == 'standard'
        assert fe.scaler is not None
        
        # Test with custom parameters
        fe_custom = FeatureEngineer(
            lookback_periods=[3, 7],
            target_periods=[1],
            scale_features=False,
            scaler_type='minmax'
        )
        assert fe_custom.lookback_periods == [3, 7]
        assert fe_custom.scale_features is False
    
    def test_create_price_features(self, sample_data, feature_engineer):
        """Test price feature creation."""
        features = feature_engineer.create_price_features(sample_data)
        
        # Check basic features exist
        assert 'price_change' in features.columns
        assert 'high_low_ratio' in features.columns
        assert 'open_close_ratio' in features.columns
        assert 'volume_price_trend' in features.columns
        assert 'price_position' in features.columns
        
        # Check gap features
        assert 'gap_up' in features.columns
        assert 'gap_down' in features.columns
        assert 'gap_size' in features.columns
        
        # Check volatility features for each lookback period
        for period in feature_engineer.lookback_periods:
            assert f'volatility_{period}' in features.columns
            assert f'hl_volatility_{period}' in features.columns
            assert f'volume_volatility_{period}' in features.columns
        
        # Check data types and ranges
        assert features['gap_up'].dtype == int
        assert features['gap_down'].dtype == int
        assert (features['price_position'] >= 0).all()
        assert (features['price_position'] <= 1).all()
    
    def test_create_technical_features(self, sample_data, feature_engineer):
        """Test technical indicator feature creation."""
        features = feature_engineer.create_technical_features(sample_data)
        
        # Check moving average features
        for period in feature_engineer.lookback_periods:
            assert f'sma_{period}' in features.columns
            assert f'ema_{period}' in features.columns
            assert f'price_sma_ratio_{period}' in features.columns
            assert f'price_ema_ratio_{period}' in features.columns
            assert f'sma_ema_diff_{period}' in features.columns
        
        # Check RSI features
        for period in [14, 21, 28]:
            assert f'rsi_{period}' in features.columns
            assert f'rsi_oversold_{period}' in features.columns
            assert f'rsi_overbought_{period}' in features.columns
        
        # Check that RSI values are in valid range
        rsi_cols = [col for col in features.columns if col.startswith('rsi_') and not col.endswith(('_oversold', '_overbought'))]
        for col in rsi_cols:
            valid_rsi = features[col].dropna()
            if len(valid_rsi) > 0:
                assert (valid_rsi >= 0).all()
                assert (valid_rsi <= 100).all()
    
    def test_create_statistical_features(self, sample_data, feature_engineer):
        """Test statistical feature creation."""
        features = feature_engineer.create_statistical_features(sample_data)
        
        # Check statistical features for each lookback period
        for period in feature_engineer.lookback_periods:
            assert f'price_mean_{period}' in features.columns
            assert f'price_std_{period}' in features.columns
            assert f'price_skew_{period}' in features.columns
            assert f'price_kurt_{period}' in features.columns
            assert f'price_max_{period}' in features.columns
            assert f'price_min_{period}' in features.columns
            assert f'price_median_{period}' in features.columns
            
            # Check percentiles
            assert f'price_percentile_25_{period}' in features.columns
            assert f'price_percentile_75_{period}' in features.columns
            
            # Check volume statistics
            assert f'volume_mean_{period}' in features.columns
            assert f'volume_std_{period}' in features.columns
            assert f'volume_ratio_{period}' in features.columns
        
        # Check that standard deviation is non-negative
        std_cols = [col for col in features.columns if 'std' in col]
        for col in std_cols:
            valid_std = features[col].dropna()
            if len(valid_std) > 0:
                assert (valid_std >= 0).all()
    
    def test_create_momentum_features(self, sample_data, feature_engineer):
        """Test momentum feature creation."""
        features = feature_engineer.create_momentum_features(sample_data)
        
        # Check momentum features
        for period in feature_engineer.lookback_periods:
            assert f'momentum_{period}' in features.columns
            assert f'roc_{period}' in features.columns
            assert f'momentum_accel_{period}' in features.columns
            assert f'rs_{period}' in features.columns
    
    def test_create_pattern_features(self, sample_data, feature_engineer):
        """Test candlestick pattern feature creation."""
        features = feature_engineer.create_pattern_features(sample_data)
        
        # Check basic pattern features
        assert 'body_size' in features.columns
        assert 'upper_shadow' in features.columns
        assert 'lower_shadow' in features.columns
        assert 'body_ratio' in features.columns
        
        # Check candlestick patterns
        assert 'bullish_candle' in features.columns
        assert 'bearish_candle' in features.columns
        assert 'doji' in features.columns
        assert 'hammer' in features.columns
        assert 'shooting_star' in features.columns
        
        # Check consecutive patterns
        for period in [2, 3, 4]:
            assert f'consecutive_bullish_{period}' in features.columns
            assert f'consecutive_bearish_{period}' in features.columns
        
        # Check data types
        binary_cols = ['bullish_candle', 'bearish_candle', 'doji', 'hammer', 'shooting_star']
        for col in binary_cols:
            assert features[col].dtype == int
            assert set(features[col].dropna().unique()).issubset({0, 1})
    
    def test_create_time_features(self, sample_data, feature_engineer):
        """Test time-based feature creation."""
        features = feature_engineer.create_time_features(sample_data)
        
        # Check datetime features
        assert 'hour' in features.columns
        assert 'day_of_week' in features.columns
        assert 'day_of_month' in features.columns
        assert 'month' in features.columns
        assert 'quarter' in features.columns
        
        # Check cyclical encoding
        assert 'hour_sin' in features.columns
        assert 'hour_cos' in features.columns
        assert 'day_sin' in features.columns
        assert 'day_cos' in features.columns
        assert 'month_sin' in features.columns
        assert 'month_cos' in features.columns
        
        # Check session and weekend indicators
        assert 'asian_session' in features.columns
        assert 'european_session' in features.columns
        assert 'american_session' in features.columns
        assert 'weekend' in features.columns
        
        # Check ranges
        assert (features['hour'] >= 0).all()
        assert (features['hour'] <= 23).all()
        assert (features['day_of_week'] >= 0).all()
        assert (features['day_of_week'] <= 6).all()
        assert (features['month'] >= 1).all()
        assert (features['month'] <= 12).all()
        
        # Check cyclical encoding ranges
        assert (features['hour_sin'] >= -1).all()
        assert (features['hour_sin'] <= 1).all()
        assert (features['hour_cos'] >= -1).all()
        assert (features['hour_cos'] <= 1).all()
    
    def test_create_targets_classification(self, sample_data, feature_engineer):
        """Test classification target creation."""
        targets = feature_engineer.create_targets(sample_data, target_type='classification')
        
        # Check target columns exist
        for period in feature_engineer.target_periods:
            assert f'return_{period}d' in targets.columns
            assert f'target_{period}d' in targets.columns
            assert f'target_multiclass_{period}d' in targets.columns
        
        # Check target values are in valid range
        for period in feature_engineer.target_periods:
            target_col = f'target_{period}d'
            valid_targets = targets[target_col].dropna()
            if len(valid_targets) > 0:
                assert set(valid_targets.unique()).issubset({-1, 0, 1})
            
            # Check multiclass targets
            multiclass_col = f'target_multiclass_{period}d'
            valid_multiclass = targets[multiclass_col].dropna()
            if len(valid_multiclass) > 0:
                assert set(valid_multiclass.unique()).issubset({0, 1, 2, 3, 4})
    
    def test_create_targets_regression(self, sample_data, feature_engineer):
        """Test regression target creation."""
        targets = feature_engineer.create_targets(sample_data, target_type='regression')
        
        # Check return columns exist
        for period in feature_engineer.target_periods:
            assert f'return_{period}d' in targets.columns
        
        # Should not have classification targets
        for period in feature_engineer.target_periods:
            assert f'target_{period}d' not in targets.columns
    
    def test_engineer_features_full(self, sample_data, feature_engineer):
        """Test full feature engineering pipeline."""
        features_df, targets_df = feature_engineer.engineer_features(
            sample_data, create_targets=True, target_type='classification'
        )
        
        # Check that features and targets are returned
        assert isinstance(features_df, pd.DataFrame)
        assert isinstance(targets_df, pd.DataFrame)
        assert len(features_df) == len(sample_data)
        assert len(targets_df) == len(sample_data)
        
        # Check that feature names are stored
        assert len(feature_engineer.feature_names) > 0
        assert feature_engineer.feature_names == features_df.columns.tolist()
        
        # Check for various feature types
        feature_names = features_df.columns.tolist()
        
        # Should have price features
        assert any('price_change' in name for name in feature_names)
        
        # Should have technical features
        assert any('sma_' in name for name in feature_names)
        assert any('rsi_' in name for name in feature_names)
        
        # Should have statistical features
        assert any('volatility_' in name for name in feature_names)
        
        # Should have momentum features
        assert any('momentum_' in name for name in feature_names)
        
        # Should have pattern features
        assert any('bullish_candle' in name for name in feature_names)
        
        # Should have time features
        assert any('hour' in name for name in feature_names)
    
    def test_fit_transform_scaler(self, sample_data, feature_engineer):
        """Test feature scaling functionality."""
        features_df, _ = feature_engineer.engineer_features(
            sample_data, create_targets=False
        )
        
        # Test fit_scaler
        feature_engineer.fit_scaler(features_df)
        assert feature_engineer.scaler is not None
        
        # Test transform_features
        scaled_features = feature_engineer.transform_features(features_df)
        assert scaled_features.shape == features_df.shape
        assert scaled_features.columns.tolist() == features_df.columns.tolist()
        
        # Test fit_transform_features
        scaled_features2 = feature_engineer.fit_transform_features(features_df)
        assert scaled_features2.shape == features_df.shape
    
    def test_prepare_sequences(self, sample_data, feature_engineer):
        """Test sequence preparation for LSTM models."""
        features_df, targets_df = feature_engineer.engineer_features(
            sample_data, create_targets=True, target_type='classification'
        )
        
        sequence_length = 10
        X_sequences, y_sequences = feature_engineer.prepare_sequences(
            features_df, targets_df, sequence_length=sequence_length
        )
        
        # Check sequence shapes
        assert isinstance(X_sequences, np.ndarray)
        assert isinstance(y_sequences, np.ndarray)
        assert len(X_sequences.shape) == 3  # (samples, sequence_length, features)
        assert X_sequences.shape[1] == sequence_length
        assert X_sequences.shape[2] == len(features_df.columns)
        assert len(y_sequences.shape) == 2  # (samples, targets)
        assert X_sequences.shape[0] == y_sequences.shape[0]
    
    def test_edge_cases(self, feature_engineer):
        """Test edge cases and error handling."""
        # Test with insufficient data
        small_data = pd.DataFrame({
            'open': [100, 101],
            'high': [102, 103],
            'low': [99, 100],
            'close': [101, 102],
            'volume': [1000, 1100]
        })
        
        features_df, targets_df = feature_engineer.engineer_features(
            small_data, create_targets=True
        )
        
        # Should handle small datasets gracefully
        assert isinstance(features_df, pd.DataFrame)
        assert isinstance(targets_df, pd.DataFrame)
        
        # Most features should be NaN for small datasets
        assert features_df.isna().sum().sum() > 0
    
    def test_different_scaler_types(self, sample_data):
        """Test different scaler types."""
        # Test MinMax scaler
        fe_minmax = FeatureEngineer(scaler_type='minmax')
        features_df, _ = fe_minmax.engineer_features(sample_data, create_targets=False)
        scaled_features = fe_minmax.fit_transform_features(features_df)
        
        # Should have values in reasonable range after scaling
        assert isinstance(scaled_features, pd.DataFrame)
        
        # Test no scaling
        fe_no_scale = FeatureEngineer(scale_features=False)
        features_df2, _ = fe_no_scale.engineer_features(sample_data, create_targets=False)
        unscaled_features = fe_no_scale.transform_features(features_df2)
        
        # Should be identical to original features
        pd.testing.assert_frame_equal(features_df2, unscaled_features)
    
    def test_feature_importance_names(self, sample_data, feature_engineer):
        """Test feature importance names functionality."""
        features_df, _ = feature_engineer.engineer_features(
            sample_data, create_targets=False
        )
        
        importance_names = feature_engineer.get_feature_importance_names()
        assert importance_names == features_df.columns.tolist()
        assert len(importance_names) > 0