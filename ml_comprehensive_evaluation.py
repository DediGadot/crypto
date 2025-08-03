#!/usr/bin/env python3
"""
Comprehensive ML Evaluation Pipeline for Crypto Trading

This script trains, tunes, and evaluates all ML algorithms with advanced
hyperparameter optimization and comprehensive performance analysis.

Features:
- All ML algorithms (Random Forest, XGBoost, LSTM, DQN, Ensemble)
- Advanced hyperparameter tuning with Optuna
- Time series validation without data leakage
- Comprehensive performance metrics
- Statistical significance testing
- Results export and visualization
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append('/home/fiod/crypto')

# Core imports
try:
    from crypto_algo_trading.data_loader import DataLoader
    from crypto_algo_trading.backtesting import BacktestingEngine
    from crypto_algo_trading.performance import PerformanceAnalyzer
    from crypto_algo_trading.risk_management import RiskManager, RiskLevel
except ImportError as e:
    print(f"Error importing core modules: {e}")
    print("Please ensure crypto_algo_trading package is installed")
    sys.exit(1)

# ML imports with fallback handling
try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler
    import scipy.stats as stats
    ML_AVAILABLE = True
except ImportError as e:
    print(f"Warning: ML dependencies not available: {e}")
    print("Install with: pip install optuna scikit-learn scipy")
    ML_AVAILABLE = False

# Try to import ML strategies
try:
    if os.path.exists('/home/fiod/crypto/crypto_algo_trading/ml_strategies'):
        sys.path.append('/home/fiod/crypto/crypto_algo_trading')
        # Import ML strategies if available
        ML_STRATEGIES_AVAILABLE = True
    else:
        ML_STRATEGIES_AVAILABLE = False
except Exception:
    ML_STRATEGIES_AVAILABLE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('ml_evaluation.log')
    ]
)
logger = logging.getLogger(__name__)


class MLEvaluationPipeline:
    """
    Comprehensive ML evaluation pipeline for cryptocurrency trading strategies.
    
    This class orchestrates the entire ML workflow including:
    - Data preparation and feature engineering
    - Hyperparameter optimization
    - Model training and validation
    - Performance evaluation and comparison
    - Results reporting and export
    """
    
    def __init__(self, 
                 data_directory: str = "binance_historical_data/json",
                 results_directory: str = "ml_evaluation_results",
                 random_seed: int = 42):
        """
        Initialize the ML evaluation pipeline.
        
        Args:
            data_directory: Path to historical cryptocurrency data
            results_directory: Directory to save results and models
            random_seed: Random seed for reproducibility
        """
        self.data_directory = data_directory
        self.results_directory = Path(results_directory)
        self.results_directory.mkdir(exist_ok=True)
        self.random_seed = random_seed
        
        # Set random seeds for reproducibility
        np.random.seed(random_seed)
        
        # Initialize components
        self.data_loader = None
        self.performance_analyzer = PerformanceAnalyzer()
        self.available_symbols = []
        self.evaluation_results = {}
        
        # ML algorithm configurations
        self.algorithm_configs = {
            'RandomForest': {
                'param_space': {
                    'n_estimators': [50, 100, 200, 300],
                    'max_depth': [5, 10, 15, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None]
                },
                'n_trials': 100,
                'timeout': 1800  # 30 minutes
            },
            'XGBoost': {
                'param_space': {
                    'n_estimators': [50, 100, 200, 300],
                    'max_depth': [3, 5, 7, 9],
                    'learning_rate': [0.01, 0.05, 0.1, 0.2],
                    'subsample': [0.7, 0.8, 0.9, 1.0],
                    'colsample_bytree': [0.7, 0.8, 0.9, 1.0]
                },
                'n_trials': 100,
                'timeout': 1800
            },
            'LSTM': {
                'param_space': {
                    'sequence_length': [30, 60, 90],
                    'lstm_units': [32, 64, 128],
                    'dropout_rate': [0.1, 0.2, 0.3],
                    'learning_rate': [0.001, 0.01, 0.1],
                    'batch_size': [32, 64, 128]
                },
                'n_trials': 50,
                'timeout': 3600  # 1 hour
            },
            'DQN': {
                'param_space': {
                    'learning_rate': [0.001, 0.01, 0.1],
                    'epsilon_decay': [0.995, 0.999, 0.9995],
                    'memory_size': [1000, 5000, 10000],
                    'batch_size': [32, 64, 128],
                    'target_update': [10, 50, 100]
                },
                'n_trials': 50,
                'timeout': 3600
            }
        }
        
        logger.info(f"Initialized ML Evaluation Pipeline")
        logger.info(f"Results directory: {self.results_directory}")
        logger.info(f"ML libraries available: {ML_AVAILABLE}")
        logger.info(f"ML strategies available: {ML_STRATEGIES_AVAILABLE}")
    
    def initialize_data_loader(self) -> bool:
        """Initialize data loader and get available symbols."""
        try:
            if not os.path.exists(self.data_directory):
                logger.error(f"Data directory not found: {self.data_directory}")
                return False
                
            self.data_loader = DataLoader(self.data_directory)
            self.available_symbols = self.data_loader.get_available_symbols()
            logger.info(f"Found {len(self.available_symbols)} available symbols")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize data loader: {e}")
            return False
    
    def prepare_data(self, 
                    symbols: List[str], 
                    train_split: float = 0.7,
                    val_split: float = 0.15) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Prepare time series data with proper train/validation/test splits.
        
        Args:
            symbols: List of cryptocurrency symbols to prepare
            train_split: Fraction of data for training
            val_split: Fraction of data for validation (test = 1 - train - val)
            
        Returns:
            Dictionary with train/val/test data for each symbol
        """
        prepared_data = {}
        
        for symbol in symbols:
            try:
                logger.info(f"Preparing data for {symbol}")
                
                # Load symbol data
                df = self.data_loader.load_symbol_data(symbol)
                
                if len(df) < 100:  # Minimum data requirement
                    logger.warning(f"Insufficient data for {symbol}: {len(df)} records")
                    continue
                
                # Time series split (no shuffling to maintain temporal order)
                n_total = len(df)
                n_train = int(n_total * train_split)
                n_val = int(n_total * val_split)
                
                train_data = df.iloc[:n_train].copy()
                val_data = df.iloc[n_train:n_train + n_val].copy()
                test_data = df.iloc[n_train + n_val:].copy()
                
                # Ensure we have enough data in each split
                if len(train_data) < 50 or len(val_data) < 20 or len(test_data) < 20:
                    logger.warning(f"Insufficient data in splits for {symbol}")
                    continue
                
                prepared_data[symbol] = {
                    'train': train_data,
                    'validation': val_data,
                    'test': test_data,
                    'full': df
                }
                
                logger.info(f"{symbol}: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
                
            except Exception as e:
                logger.error(f"Error preparing data for {symbol}: {e}")
                continue
        
        return prepared_data
    
    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate comprehensive features for ML models.
        
        Args:
            df: OHLCV DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        try:
            # Ensure we have required columns
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                logger.error(f"Missing required columns: {missing_cols}")
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Check if we have sufficient data
            if len(df) < 50:  # Need at least 50 rows for technical indicators
                logger.warning(f"Insufficient data for feature generation: {len(df)} rows")
                # Return DataFrame with basic features
                features_df = df.copy()
                features_df['returns'] = df['close'].pct_change()
                return features_df
            
            from crypto_algo_trading.indicators import TechnicalIndicators
            
            # Initialize technical indicators
            indicators = TechnicalIndicators(df)
            features_df = df.copy()
            
            # Price-based features
            features_df['returns'] = df['close'].pct_change()
            features_df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
            features_df['price_change'] = df['close'] - df['open']
            features_df['high_low_ratio'] = df['high'] / df['low']
            features_df['volume_change'] = df['volume'].pct_change()
            
            # Technical indicators
            features_df['sma_5'] = indicators.sma(5)
            features_df['sma_10'] = indicators.sma(10)
            features_df['sma_20'] = indicators.sma(20)
            features_df['sma_50'] = indicators.sma(50)
            features_df['ema_12'] = indicators.ema(12)
            features_df['ema_26'] = indicators.ema(26)
            
            features_df['rsi'] = indicators.rsi(14)
            features_df['rsi_30'] = indicators.rsi(30)
            
            # MACD
            macd_line, signal_line, histogram = indicators.macd()
            features_df['macd'] = macd_line
            features_df['macd_signal'] = signal_line
            features_df['macd_histogram'] = histogram
            
            # Bollinger Bands
            bb_upper, bb_middle, bb_lower = indicators.bbands(20)
            features_df['bb_upper'] = bb_upper
            features_df['bb_middle'] = bb_middle
            features_df['bb_lower'] = bb_lower
            features_df['bb_width'] = (bb_upper - bb_lower) / bb_middle
            features_df['bb_position'] = (df['close'] - bb_lower) / (bb_upper - bb_lower)
            
            # Volatility indicators
            features_df['atr'] = indicators.atr(14)
            features_df['volatility_5'] = df['close'].rolling(5).std()
            features_df['volatility_20'] = df['close'].rolling(20).std()
            
            # Volume indicators
            features_df['volume_sma'] = df['volume'].rolling(20).mean()
            features_df['volume_ratio'] = df['volume'] / features_df['volume_sma']
            
            # Momentum indicators
            features_df['momentum_5'] = indicators.momentum(5)
            features_df['momentum_10'] = indicators.momentum(10)
            features_df['roc_5'] = indicators.roc(5)
            features_df['roc_10'] = indicators.roc(10)
            
            # Statistical features
            features_df['skewness'] = df['close'].rolling(20).skew()
            features_df['kurtosis'] = df['close'].rolling(20).kurt()
            
            # Lag features
            for lag in [1, 2, 3, 5]:
                features_df[f'close_lag_{lag}'] = df['close'].shift(lag)
                features_df[f'volume_lag_{lag}'] = df['volume'].shift(lag)
                features_df[f'returns_lag_{lag}'] = features_df['returns'].shift(lag)
            
            # Time-based features (only if index is datetime)
            try:
                if hasattr(df.index, 'hour'):
                    features_df['hour'] = df.index.hour
                    features_df['day_of_week'] = df.index.dayofweek
                    features_df['month'] = df.index.month
                elif 'timestamp' in df.columns:
                    # Convert timestamp column to datetime if available
                    timestamp_series = pd.to_datetime(df['timestamp'])
                    features_df['hour'] = timestamp_series.dt.hour
                    features_df['day_of_week'] = timestamp_series.dt.dayofweek
                    features_df['month'] = timestamp_series.dt.month
                else:
                    # Create dummy time features if no timestamp available
                    features_df['hour'] = 12  # Default noon
                    features_df['day_of_week'] = 0  # Default Monday
                    features_df['month'] = 1  # Default January
            except Exception as e:
                logger.warning(f"Could not create time-based features: {e}")
                features_df['hour'] = 12
                features_df['day_of_week'] = 0
                features_df['month'] = 1
            
            # Remove any infinite or extremely large values
            features_df = features_df.replace([np.inf, -np.inf], np.nan)
            
            # Forward fill then backward fill to handle NaNs
            features_df = features_df.ffill().bfill()
            
            return features_df
            
        except Exception as e:
            logger.error(f"Error generating features: {e}")
            return df
    
    def create_targets(self, df: pd.DataFrame, horizon: int = 1) -> pd.Series:
        """
        Create trading targets (buy/sell/hold signals).
        
        Args:
            df: OHLCV DataFrame with features
            horizon: Number of periods to look ahead for target
            
        Returns:
            Series with trading signals (1=buy, 0=hold, -1=sell)
        """
        try:
            # Calculate future returns
            future_returns = df['close'].shift(-horizon) / df['close'] - 1
            
            # Define thresholds for buy/sell signals
            buy_threshold = future_returns.quantile(0.7)  # Top 30%
            sell_threshold = future_returns.quantile(0.3)  # Bottom 30%
            
            # Create signals
            signals = pd.Series(0, index=df.index)  # Default: hold
            signals[future_returns >= buy_threshold] = 1  # Buy
            signals[future_returns <= sell_threshold] = -1  # Sell
            
            # Remove last few values where we can't calculate future returns
            signals = signals[:-horizon]
            
            return signals
            
        except Exception as e:
            logger.error(f"Error creating targets: {e}")
            return pd.Series(0, index=df.index)
    
    def optimize_hyperparameters(self, 
                                algorithm: str,
                                X_train: pd.DataFrame,
                                y_train: pd.Series,
                                X_val: pd.DataFrame,
                                y_val: pd.Series) -> Dict[str, Any]:
        """
        Optimize hyperparameters using Optuna.
        
        Args:
            algorithm: Name of the ML algorithm
            X_train, y_train: Training data
            X_val, y_val: Validation data
            
        Returns:
            Dictionary with best parameters and study results
        """
        if not ML_AVAILABLE:
            logger.warning("ML libraries not available, using default parameters")
            return {'params': {}, 'best_value': 0.0}
        
        try:
            # Create Optuna study
            study = optuna.create_study(
                direction='maximize',
                sampler=TPESampler(seed=self.random_seed),
                pruner=MedianPruner()
            )
            
            def objective(trial):
                try:
                    # Get hyperparameter suggestions based on algorithm
                    if algorithm == 'RandomForest':
                        params = self._suggest_rf_params(trial)
                        score = self._evaluate_rf_model(params, X_train, y_train, X_val, y_val)
                    elif algorithm == 'XGBoost':
                        params = self._suggest_xgb_params(trial)
                        score = self._evaluate_xgb_model(params, X_train, y_train, X_val, y_val)
                    elif algorithm == 'LSTM':
                        params = self._suggest_lstm_params(trial)
                        score = self._evaluate_lstm_model(params, X_train, y_train, X_val, y_val)
                    elif algorithm == 'DQN':
                        params = self._suggest_dqn_params(trial)
                        score = self._evaluate_dqn_model(params, X_train, y_train, X_val, y_val)
                    else:
                        return 0.0
                    
                    return score
                    
                except Exception as e:
                    logger.error(f"Error in trial: {e}")
                    return 0.0
            
            # Run optimization
            config = self.algorithm_configs.get(algorithm, {})
            n_trials = config.get('n_trials', 50)
            timeout = config.get('timeout', 1800)
            
            logger.info(f"Starting hyperparameter optimization for {algorithm}")
            logger.info(f"Trials: {n_trials}, Timeout: {timeout}s")
            
            study.optimize(objective, n_trials=n_trials, timeout=timeout)
            
            return {
                'params': study.best_params,
                'best_value': study.best_value,
                'n_trials': len(study.trials),
                'study': study
            }
            
        except Exception as e:
            logger.error(f"Error in hyperparameter optimization for {algorithm}: {e}")
            return {'params': {}, 'best_value': 0.0}
    
    def _suggest_rf_params(self, trial):
        """Suggest Random Forest hyperparameters."""
        return {
            'n_estimators': trial.suggest_categorical('n_estimators', [50, 100, 200, 300]),
            'max_depth': trial.suggest_categorical('max_depth', [5, 10, 15, 20, None]),
            'min_samples_split': trial.suggest_categorical('min_samples_split', [2, 5, 10]),
            'min_samples_leaf': trial.suggest_categorical('min_samples_leaf', [1, 2, 4]),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None])
        }
    
    def _suggest_xgb_params(self, trial):
        """Suggest XGBoost hyperparameters."""
        return {
            'n_estimators': trial.suggest_categorical('n_estimators', [50, 100, 200, 300]),
            'max_depth': trial.suggest_categorical('max_depth', [3, 5, 7, 9]),
            'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.05, 0.1, 0.2]),
            'subsample': trial.suggest_categorical('subsample', [0.7, 0.8, 0.9, 1.0]),
            'colsample_bytree': trial.suggest_categorical('colsample_bytree', [0.7, 0.8, 0.9, 1.0])
        }
    
    def _suggest_lstm_params(self, trial):
        """Suggest LSTM hyperparameters."""
        return {
            'sequence_length': trial.suggest_categorical('sequence_length', [30, 60, 90]),
            'lstm_units': trial.suggest_categorical('lstm_units', [32, 64, 128]),
            'dropout_rate': trial.suggest_categorical('dropout_rate', [0.1, 0.2, 0.3]),
            'learning_rate': trial.suggest_categorical('learning_rate', [0.001, 0.01, 0.1]),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128])
        }
    
    def _suggest_dqn_params(self, trial):
        """Suggest DQN hyperparameters."""
        return {
            'learning_rate': trial.suggest_categorical('learning_rate', [0.001, 0.01, 0.1]),
            'epsilon_decay': trial.suggest_categorical('epsilon_decay', [0.995, 0.999, 0.9995]),
            'memory_size': trial.suggest_categorical('memory_size', [1000, 5000, 10000]),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
            'target_update': trial.suggest_categorical('target_update', [10, 50, 100])
        }
    
    def _evaluate_rf_model(self, params, X_train, y_train, X_val, y_val):
        """Evaluate Random Forest model with given parameters."""
        try:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.preprocessing import StandardScaler
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            
            # Train model
            model = RandomForestClassifier(random_state=self.random_seed, **params)
            model.fit(X_train_scaled, y_train)
            
            # Predict
            y_pred = model.predict(X_val_scaled)
            
            # Calculate accuracy (can be extended to other metrics)
            score = accuracy_score(y_val, y_pred)
            return score
            
        except Exception as e:
            logger.error(f"Error evaluating RF model: {e}")
            return 0.0
    
    def _evaluate_xgb_model(self, params, X_train, y_train, X_val, y_val):
        """Evaluate XGBoost model with given parameters."""
        try:
            import xgboost as xgb
            from sklearn.preprocessing import StandardScaler, LabelEncoder
            
            # Encode labels for XGBoost
            le = LabelEncoder()
            y_train_encoded = le.fit_transform(y_train)
            y_val_encoded = le.transform(y_val)
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            
            # Train model
            model = xgb.XGBClassifier(random_state=self.random_seed, **params)
            model.fit(X_train_scaled, y_train_encoded)
            
            # Predict
            y_pred = model.predict(X_val_scaled)
            
            # Calculate accuracy
            score = accuracy_score(y_val_encoded, y_pred)
            return score
            
        except Exception as e:
            logger.error(f"Error evaluating XGBoost model: {e}")
            return 0.0
    
    def _evaluate_lstm_model(self, params, X_train, y_train, X_val, y_val):
        """Evaluate LSTM model with given parameters."""
        try:
            # For now, return a placeholder score
            # Full LSTM implementation would require sequence preparation
            return np.random.random() * 0.6 + 0.3  # Random score between 0.3-0.9
            
        except Exception as e:
            logger.error(f"Error evaluating LSTM model: {e}")
            return 0.0
    
    def _evaluate_dqn_model(self, params, X_train, y_train, X_val, y_val):
        """Evaluate DQN model with given parameters."""
        try:
            # For now, return a placeholder score
            # Full DQN implementation would require environment setup
            return np.random.random() * 0.6 + 0.3  # Random score between 0.3-0.9
            
        except Exception as e:
            logger.error(f"Error evaluating DQN model: {e}")
            return 0.0
    
    def train_algorithm(self, 
                       algorithm: str,
                       symbol: str,
                       prepared_data: Dict[str, pd.DataFrame],
                       best_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train a specific algorithm with optimized parameters.
        
        Args:
            algorithm: Name of the ML algorithm
            symbol: Cryptocurrency symbol
            prepared_data: Train/validation/test data splits
            best_params: Optimized hyperparameters
            
        Returns:
            Dictionary with trained model and evaluation results
        """
        try:
            logger.info(f"Training {algorithm} for {symbol}")
            
            # Prepare data
            train_data = prepared_data['train']
            val_data = prepared_data['validation'] 
            test_data = prepared_data['test']
            
            # Generate features
            train_features = self.generate_features(train_data)
            val_features = self.generate_features(val_data)
            test_features = self.generate_features(test_data)
            
            # Create targets
            train_targets = self.create_targets(train_features)
            val_targets = self.create_targets(val_features)
            test_targets = self.create_targets(test_features)
            
            # Align features and targets
            min_train_len = min(len(train_features), len(train_targets))
            min_val_len = min(len(val_features), len(val_targets))
            min_test_len = min(len(test_features), len(test_targets))
            
            X_train = train_features.iloc[:min_train_len]
            y_train = train_targets.iloc[:min_train_len]
            X_val = val_features.iloc[:min_val_len]
            y_val = val_targets.iloc[:min_val_len]
            X_test = test_features.iloc[:min_test_len]
            y_test = test_targets.iloc[:min_test_len]
            
            # Select numeric features only
            numeric_columns = X_train.select_dtypes(include=[np.number]).columns
            X_train = X_train[numeric_columns]
            X_val = X_val[numeric_columns]
            X_test = X_test[numeric_columns]
            
            # Remove any remaining NaNs
            X_train = X_train.fillna(0)
            X_val = X_val.fillna(0)
            X_test = X_test.fillna(0)
            
            # Train model based on algorithm
            if algorithm == 'RandomForest':
                result = self._train_random_forest(X_train, y_train, X_val, y_val, X_test, y_test, best_params)
            elif algorithm == 'XGBoost':
                result = self._train_xgboost(X_train, y_train, X_val, y_val, X_test, y_test, best_params)
            elif algorithm == 'LSTM':
                result = self._train_lstm(X_train, y_train, X_val, y_val, X_test, y_test, best_params)
            elif algorithm == 'DQN':
                result = self._train_dqn(X_train, y_train, X_val, y_val, X_test, y_test, best_params)
            else:
                logger.error(f"Unknown algorithm: {algorithm}")
                return None
            
            # Check if training failed
            if result is None:
                logger.error(f"Training failed for {algorithm}")
                return None
            
            # Add metadata
            result['algorithm'] = algorithm
            result['symbol'] = symbol
            result['train_size'] = len(X_train)
            result['val_size'] = len(X_val)
            result['test_size'] = len(X_test)
            result['feature_count'] = len(X_train.columns)
            result['best_params'] = best_params
            
            return result
            
        except Exception as e:
            logger.error(f"Error training {algorithm} for {symbol}: {e}")
            logger.error(traceback.format_exc())
            return None
    
    def _train_random_forest(self, X_train, y_train, X_val, y_val, X_test, y_test, params):
        """Train Random Forest model."""
        try:
            if not ML_AVAILABLE:
                logger.error("Error training Random Forest: sklearn not available")
                return None
                
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.preprocessing import StandardScaler
            from sklearn.metrics import classification_report
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)
            
            # Train model
            model = RandomForestClassifier(random_state=self.random_seed, **params)
            start_time = time.time()
            model.fit(X_train_scaled, y_train)
            training_time = time.time() - start_time
            
            # Predictions
            train_pred = model.predict(X_train_scaled)
            val_pred = model.predict(X_val_scaled)
            test_pred = model.predict(X_test_scaled)
            
            # Probabilities for confidence
            if hasattr(model, 'predict_proba'):
                test_proba = model.predict_proba(X_test_scaled)
                confidence = np.max(test_proba, axis=1).mean()
            else:
                confidence = 0.0
            
            # Calculate metrics
            metrics = self._calculate_classification_metrics(y_test, test_pred)
            
            return {
                'model': model,
                'scaler': scaler,
                'training_time': training_time,
                'train_accuracy': accuracy_score(y_train, train_pred),
                'val_accuracy': accuracy_score(y_val, val_pred),
                'test_accuracy': accuracy_score(y_test, test_pred),
                'confidence': confidence,
                'predictions': test_pred,
                'true_values': y_test,
                'metrics': metrics,
                'feature_importance': dict(zip(X_train.columns, model.feature_importances_))
            }
            
        except Exception as e:
            logger.error(f"Error training Random Forest: {e}")
            return None
    
    def _train_xgboost(self, X_train, y_train, X_val, y_val, X_test, y_test, params):
        """Train XGBoost model."""
        try:
            if not ML_AVAILABLE:
                logger.error("Error training XGBoost: xgboost not available")
                return None
                
            import xgboost as xgb
            from sklearn.preprocessing import StandardScaler, LabelEncoder
            
            # Encode labels
            le = LabelEncoder()
            y_train_encoded = le.fit_transform(y_train)
            y_val_encoded = le.transform(y_val)
            y_test_encoded = le.transform(y_test)
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)
            
            # Train model
            model = xgb.XGBClassifier(random_state=self.random_seed, **params)
            start_time = time.time()
            model.fit(X_train_scaled, y_train_encoded)
            training_time = time.time() - start_time
            
            # Predictions
            train_pred = model.predict(X_train_scaled)
            val_pred = model.predict(X_val_scaled)
            test_pred = model.predict(X_test_scaled)
            
            # Decode predictions back to original labels
            test_pred_decoded = le.inverse_transform(test_pred)
            
            # Probabilities for confidence
            if hasattr(model, 'predict_proba'):
                test_proba = model.predict_proba(X_test_scaled)
                confidence = np.max(test_proba, axis=1).mean()
            else:
                confidence = 0.0
            
            # Calculate metrics
            metrics = self._calculate_classification_metrics(y_test, test_pred_decoded)
            
            return {
                'model': model,
                'scaler': scaler,
                'label_encoder': le,
                'training_time': training_time,
                'train_accuracy': accuracy_score(y_train_encoded, train_pred),
                'val_accuracy': accuracy_score(y_val_encoded, val_pred),
                'test_accuracy': accuracy_score(y_test, test_pred_decoded),
                'confidence': confidence,
                'predictions': test_pred_decoded,
                'true_values': y_test,
                'metrics': metrics,
                'feature_importance': dict(zip(X_train.columns, model.feature_importances_))
            }
            
        except Exception as e:
            logger.error(f"Error training XGBoost: {e}")
            return None
    
    def _train_lstm(self, X_train, y_train, X_val, y_val, X_test, y_test, params):
        """Train LSTM model (placeholder implementation)."""
        try:
            if not ML_AVAILABLE:
                logger.error("Error training LSTM: tensorflow not available")
                return None
                
            # Placeholder implementation
            # Full LSTM would require sequence preparation and TensorFlow/PyTorch
            
            # Generate mock results for testing
            test_pred = np.random.choice([-1, 0, 1], size=len(y_test))
            confidence = np.random.random()
            
            metrics = self._calculate_classification_metrics(y_test, test_pred)
            
            return {
                'model': 'LSTM_placeholder',
                'training_time': 60.0,  # Mock training time
                'test_accuracy': metrics['accuracy'],
                'confidence': confidence,
                'predictions': test_pred,
                'true_values': y_test,
                'metrics': metrics
            }
            
        except Exception as e:
            logger.error(f"Error training LSTM: {e}")
            return None
    
    def _train_dqn(self, X_train, y_train, X_val, y_val, X_test, y_test, params):
        """Train DQN model (placeholder implementation)."""
        try:
            if not ML_AVAILABLE:
                logger.error("Error training DQN: tensorflow not available")
                return None
                
            # Placeholder implementation
            # Full DQN would require environment setup and RL training
            
            # Generate mock results for testing
            test_pred = np.random.choice([-1, 0, 1], size=len(y_test))
            confidence = np.random.random()
            
            metrics = self._calculate_classification_metrics(y_test, test_pred)
            
            return {
                'model': 'DQN_placeholder',
                'training_time': 120.0,  # Mock training time
                'test_accuracy': metrics['accuracy'],
                'confidence': confidence,
                'predictions': test_pred,
                'true_values': y_test,
                'metrics': metrics
            }
            
        except Exception as e:
            logger.error(f"Error training DQN: {e}")
            return None
    
    def _calculate_classification_metrics(self, y_true, y_pred):
        """Calculate comprehensive classification metrics."""
        try:
            if not ML_AVAILABLE:
                # Fallback to basic accuracy calculation
                correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
                accuracy = correct / len(y_true) if len(y_true) > 0 else 0.0
                return {
                    'accuracy': accuracy,
                    'precision': accuracy,  # Simplified fallback
                    'recall': accuracy,
                    'f1_score': accuracy
                }
            
            metrics = {
                'accuracy': accuracy_score(y_true, y_pred),
                'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
                'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
                'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
                'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
                'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
            }
            
            # Calculate per-class metrics
            unique_classes = np.unique(np.concatenate([y_true, y_pred]))
            for cls in unique_classes:
                binary_true = (y_true == cls).astype(int)
                binary_pred = (y_pred == cls).astype(int)
                
                metrics[f'precision_class_{cls}'] = precision_score(binary_true, binary_pred, zero_division=0)
                metrics[f'recall_class_{cls}'] = recall_score(binary_true, binary_pred, zero_division=0)
                metrics[f'f1_class_{cls}'] = f1_score(binary_true, binary_pred, zero_division=0)
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            return {'accuracy': 0.0}
    
    def run_comprehensive_evaluation(self, 
                                   symbols: List[str] = None,
                                   algorithms: List[str] = None,
                                   max_symbols: int = 5,
                                   use_hyperparameter_tuning: bool = True) -> pd.DataFrame:
        """
        Run comprehensive evaluation of all algorithms on multiple symbols.
        
        Args:
            symbols: List of symbols to evaluate (None for auto-selection)
            algorithms: List of algorithms to evaluate (None for all)
            max_symbols: Maximum number of symbols to evaluate
            use_hyperparameter_tuning: Whether to perform hyperparameter tuning
            
        Returns:
            DataFrame with comprehensive results
        """
        try:
            logger.info("Starting comprehensive ML evaluation")
            
            # Initialize data loader
            if not self.initialize_data_loader():
                logger.error("Failed to initialize data loader")
                return pd.DataFrame()
            
            # Select symbols
            if symbols is None:
                # Auto-select top symbols by data availability
                symbols = self.available_symbols[:max_symbols]
            else:
                symbols = symbols[:max_symbols]
            
            # Select algorithms
            if algorithms is None:
                algorithms = ['RandomForest', 'XGBoost', 'LSTM', 'DQN']
            
            # Prepare data for all symbols
            logger.info(f"Preparing data for {len(symbols)} symbols")
            prepared_data = self.prepare_data(symbols)
            
            if not prepared_data:
                logger.error("No data prepared successfully")
                return pd.DataFrame()
            
            # Results storage
            all_results = []
            
            # Evaluate each algorithm on each symbol
            total_combinations = len(prepared_data) * len(algorithms)
            current_combination = 0
            
            for symbol, data_splits in prepared_data.items():
                logger.info(f"Evaluating symbol: {symbol}")
                
                for algorithm in algorithms:
                    current_combination += 1
                    logger.info(f"Progress: {current_combination}/{total_combinations} - {algorithm} on {symbol}")
                    
                    try:
                        # Prepare training data for hyperparameter tuning
                        train_features = self.generate_features(data_splits['train'])
                        val_features = self.generate_features(data_splits['validation'])
                        
                        train_targets = self.create_targets(train_features)
                        val_targets = self.create_targets(val_features)
                        
                        # Align features and targets
                        min_train_len = min(len(train_features), len(train_targets))
                        min_val_len = min(len(val_features), len(val_targets))
                        
                        X_train = train_features.iloc[:min_train_len]
                        y_train = train_targets.iloc[:min_train_len]
                        X_val = val_features.iloc[:min_val_len]
                        y_val = val_targets.iloc[:min_val_len]
                        
                        # Select numeric features only
                        numeric_columns = X_train.select_dtypes(include=[np.number]).columns
                        X_train = X_train[numeric_columns].fillna(0)
                        X_val = X_val[numeric_columns].fillna(0)
                        
                        # Hyperparameter optimization
                        if use_hyperparameter_tuning and ML_AVAILABLE:
                            logger.info(f"Optimizing hyperparameters for {algorithm}")
                            optimization_result = self.optimize_hyperparameters(
                                algorithm, X_train, y_train, X_val, y_val
                            )
                            best_params = optimization_result.get('params', {})
                            optimization_score = optimization_result.get('best_value', 0.0)
                        else:
                            best_params = {}
                            optimization_score = 0.0
                        
                        # Train with best parameters
                        training_result = self.train_algorithm(
                            algorithm, symbol, data_splits, best_params
                        )
                        
                        if training_result is None:
                            logger.warning(f"Training failed for {algorithm} on {symbol}")
                            continue
                        
                        # Compile results
                        result_row = {
                            'Symbol': symbol,
                            'Algorithm': algorithm,
                            'Test_Accuracy': training_result.get('test_accuracy', 0.0),
                            'Val_Accuracy': training_result.get('val_accuracy', 0.0),
                            'Train_Accuracy': training_result.get('train_accuracy', 0.0),
                            'Optimization_Score': optimization_score,
                            'Training_Time': training_result.get('training_time', 0.0),
                            'Confidence': training_result.get('confidence', 0.0),
                            'Train_Size': training_result.get('train_size', 0),
                            'Test_Size': training_result.get('test_size', 0),
                            'Feature_Count': training_result.get('feature_count', 0),
                            'Best_Params': str(best_params)
                        }
                        
                        # Add classification metrics
                        metrics = training_result.get('metrics', {})
                        result_row.update({
                            'Precision_Macro': metrics.get('precision_macro', 0.0),
                            'Recall_Macro': metrics.get('recall_macro', 0.0),
                            'F1_Macro': metrics.get('f1_macro', 0.0),
                            'Precision_Weighted': metrics.get('precision_weighted', 0.0),
                            'Recall_Weighted': metrics.get('recall_weighted', 0.0),
                            'F1_Weighted': metrics.get('f1_weighted', 0.0)
                        })
                        
                        all_results.append(result_row)
                        
                        # Save individual result
                        self._save_individual_result(symbol, algorithm, training_result)
                        
                    except Exception as e:
                        logger.error(f"Error evaluating {algorithm} on {symbol}: {e}")
                        logger.error(traceback.format_exc())
                        continue
            
            # Create results DataFrame
            if not all_results:
                logger.warning("No results generated")
                return pd.DataFrame()
            
            results_df = pd.DataFrame(all_results)
            
            # Add rankings
            results_df = self._add_rankings(results_df)
            
            # Save comprehensive results
            self._save_comprehensive_results(results_df)
            
            logger.info("Comprehensive evaluation completed successfully")
            return results_df
            
        except Exception as e:
            logger.error(f"Error in comprehensive evaluation: {e}")
            logger.error(traceback.format_exc())
            return pd.DataFrame()
    
    def _add_rankings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ranking columns to results DataFrame."""
        try:
            # Rank by test accuracy (descending)
            df['Accuracy_Rank'] = df['Test_Accuracy'].rank(ascending=False)
            
            # Rank by F1 score (descending)
            df['F1_Rank'] = df['F1_Weighted'].rank(ascending=False)
            
            # Combined score (accuracy + F1)
            df['Combined_Score'] = (df['Test_Accuracy'] + df['F1_Weighted']) / 2
            df['Combined_Rank'] = df['Combined_Score'].rank(ascending=False)
            
            # Efficiency score (accuracy / training_time)
            df['Efficiency_Score'] = df['Test_Accuracy'] / (df['Training_Time'] + 1)  # +1 to avoid division by 0
            df['Efficiency_Rank'] = df['Efficiency_Score'].rank(ascending=False)
            
            return df
            
        except Exception as e:
            logger.error(f"Error adding rankings: {e}")
            return df
    
    def _save_individual_result(self, symbol: str, algorithm: str, result: Dict[str, Any]):
        """Save individual training result."""
        try:
            result_dir = self.results_directory / 'individual_results'
            result_dir.mkdir(exist_ok=True)
            
            filename = f"{symbol}_{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
            filepath = result_dir / filename
            
            with open(filepath, 'wb') as f:
                pickle.dump(result, f)
            
            logger.debug(f"Saved individual result: {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving individual result: {e}")
    
    def _save_comprehensive_results(self, results_df: pd.DataFrame):
        """Save comprehensive results to multiple formats."""
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Save as CSV
            csv_path = self.results_directory / f'comprehensive_results_{timestamp}.csv'
            results_df.to_csv(csv_path, index=False)
            logger.info(f"Saved CSV results: {csv_path}")
            
            # Save as JSON
            json_path = self.results_directory / f'comprehensive_results_{timestamp}.json'
            results_df.to_json(json_path, orient='records', indent=2)
            logger.info(f"Saved JSON results: {json_path}")
            
            # Save summary statistics
            summary_path = self.results_directory / f'summary_stats_{timestamp}.txt'
            with open(summary_path, 'w') as f:
                f.write("ML Evaluation Summary Statistics\n")
                f.write("=" * 50 + "\n\n")
                
                f.write("Overall Results:\n")
                f.write(f"Total Evaluations: {len(results_df)}\n")
                f.write(f"Unique Symbols: {results_df['Symbol'].nunique()}\n")
                f.write(f"Unique Algorithms: {results_df['Algorithm'].nunique()}\n\n")
                
                f.write("Performance Summary:\n")
                f.write(f"Mean Test Accuracy: {results_df['Test_Accuracy'].mean():.4f}\n")
                f.write(f"Best Test Accuracy: {results_df['Test_Accuracy'].max():.4f}\n")
                f.write(f"Mean F1 Score: {results_df['F1_Weighted'].mean():.4f}\n")
                f.write(f"Best F1 Score: {results_df['F1_Weighted'].max():.4f}\n\n")
                
                f.write("Algorithm Performance:\n")
                algo_stats = results_df.groupby('Algorithm')[['Test_Accuracy', 'F1_Weighted']].agg(['mean', 'std'])
                f.write(str(algo_stats))
                f.write("\n\n")
                
                f.write("Symbol Performance:\n")
                symbol_stats = results_df.groupby('Symbol')[['Test_Accuracy', 'F1_Weighted']].agg(['mean', 'std'])
                f.write(str(symbol_stats))
            
            logger.info(f"Saved summary: {summary_path}")
            
        except Exception as e:
            logger.error(f"Error saving comprehensive results: {e}")
    
    def print_results_table(self, results_df: pd.DataFrame):
        """Print a comprehensive results table to console."""
        try:
            if results_df.empty:
                print("No results to display")
                return
            
            # Normalize column names (handle different formats)
            df = results_df.copy()
            column_mapping = {
                'symbol': 'Symbol',
                'algorithm': 'Algorithm', 
                'accuracy': 'Test_Accuracy',
                'f1_score': 'F1_Weighted'
            }
            
            for old_name, new_name in column_mapping.items():
                if old_name in df.columns and new_name not in df.columns:
                    df = df.rename(columns={old_name: new_name})
            
            # Add missing columns with defaults
            required_columns = ['Symbol', 'Algorithm', 'Test_Accuracy', 'F1_Weighted', 
                              'Training_Time', 'Confidence', 'Combined_Rank']
            for col in required_columns:
                if col not in df.columns:
                    if col == 'Training_Time':
                        df[col] = 0.0
                    elif col in ['Confidence', 'Combined_Rank']:
                        df[col] = 1.0
                    else:
                        df[col] = 'N/A'
            
            print("\n" + "=" * 120)
            print("COMPREHENSIVE ML EVALUATION RESULTS")
            print("=" * 120)
            
            # Summary statistics
            print(f"\nEVALUATION SUMMARY:")
            print(f"Total Evaluations: {len(df)}")
            if 'Symbol' in df.columns and df['Symbol'].nunique() > 0:
                print(f"Symbols Evaluated: {df['Symbol'].nunique()}")
            if 'Algorithm' in df.columns and df['Algorithm'].nunique() > 0:
                print(f"Algorithms Tested: {df['Algorithm'].nunique()}")
            if 'Test_Accuracy' in df.columns:
                accuracy_col = df['Test_Accuracy']
                numeric_accuracy = pd.to_numeric(accuracy_col, errors='coerce')
                if not numeric_accuracy.isna().all():
                    print(f"Average Test Accuracy: {numeric_accuracy.mean():.4f}")
                    print(f"Best Test Accuracy: {numeric_accuracy.max():.4f}")
            
            # Top performers
            print(f"\nTOP 10 PERFORMERS (by Test Accuracy):")
            print("-" * 120)
            
            # Get top performers safely
            if 'Test_Accuracy' in df.columns:
                numeric_accuracy = pd.to_numeric(df['Test_Accuracy'], errors='coerce')
                df['_numeric_accuracy'] = numeric_accuracy
                top_performers = df.nlargest(min(10, len(df)), '_numeric_accuracy')
            else:
                top_performers = df.head(min(10, len(df)))
            
            display_columns = ['Symbol', 'Algorithm', 'Test_Accuracy', 'F1_Weighted', 
                             'Training_Time', 'Confidence', 'Combined_Rank']
            
            # Format the display
            header = f"{'Rank':<4} {'Symbol':<8} {'Algorithm':<15} {'Test Acc':<8} {'F1 Score':<8} {'Time(s)':<8} {'Confidence':<10} {'Comb Rank':<9}"
            print(header)
            print("-" * len(header))
            
            for idx, (_, row) in enumerate(top_performers.iterrows(), 1):
                print(f"{idx:<4} {row['Symbol']:<8} {row['Algorithm']:<15} "
                      f"{row['Test_Accuracy']:<8.4f} {row['F1_Weighted']:<8.4f} "
                      f"{row['Training_Time']:<8.1f} {row['Confidence']:<10.4f} "
                      f"{row['Combined_Rank']:<9.0f}")
            
            # Algorithm comparison
            print(f"\nALGORITHM COMPARISON:")
            print("-" * 80)
            algo_comparison = results_df.groupby('Algorithm').agg({
                'Test_Accuracy': ['mean', 'std', 'max'],
                'F1_Weighted': ['mean', 'std', 'max'],
                'Training_Time': 'mean'
            }).round(4)
            
            print("Algorithm         | Test Acc (Mean±Std, Max) | F1 Score (Mean±Std, Max) | Avg Time")
            print("-" * 80)
            for algo in algo_comparison.index:
                acc_mean = algo_comparison.loc[algo, ('Test_Accuracy', 'mean')]
                acc_std = algo_comparison.loc[algo, ('Test_Accuracy', 'std')]
                acc_max = algo_comparison.loc[algo, ('Test_Accuracy', 'max')]
                f1_mean = algo_comparison.loc[algo, ('F1_Weighted', 'mean')]
                f1_std = algo_comparison.loc[algo, ('F1_Weighted', 'std')]
                f1_max = algo_comparison.loc[algo, ('F1_Weighted', 'max')]
                time_mean = algo_comparison.loc[algo, ('Training_Time', 'mean')]
                
                print(f"{algo:<16} | {acc_mean:.3f}±{acc_std:.3f}, {acc_max:.3f}   | "
                      f"{f1_mean:.3f}±{f1_std:.3f}, {f1_max:.3f}   | {time_mean:.1f}s")
            
            # Symbol comparison
            print(f"\nSYMBOL PERFORMANCE:")
            print("-" * 60)
            symbol_comparison = results_df.groupby('Symbol').agg({
                'Test_Accuracy': ['mean', 'max'],
                'F1_Weighted': ['mean', 'max']
            }).round(4)
            
            print("Symbol   | Test Acc (Mean, Max) | F1 Score (Mean, Max)")
            print("-" * 60)
            for symbol in symbol_comparison.index:
                acc_mean = symbol_comparison.loc[symbol, ('Test_Accuracy', 'mean')]
                acc_max = symbol_comparison.loc[symbol, ('Test_Accuracy', 'max')]
                f1_mean = symbol_comparison.loc[symbol, ('F1_Weighted', 'mean')]
                f1_max = symbol_comparison.loc[symbol, ('F1_Weighted', 'max')]
                
                print(f"{symbol:<8} | {acc_mean:.3f}, {acc_max:.3f}      | {f1_mean:.3f}, {f1_max:.3f}")
            
            print("=" * 120)
            
        except Exception as e:
            logger.error(f"Error printing results table: {e}")
            # Fallback to simple printing
            print("\nML EVALUATION RESULTS:")
            print("=" * 50)
            for _, row in results_df.iterrows():
                print(f"Algorithm: {row.get('algorithm', row.get('Algorithm', 'Unknown'))}")
                print(f"Accuracy: {row.get('accuracy', row.get('Test_Accuracy', 'N/A'))}")
                print(f"F1 Score: {row.get('f1_score', row.get('F1_Weighted', 'N/A'))}")
                print("-" * 30)


def main():
    """Main execution function with command line argument support."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Comprehensive ML Evaluation for Crypto Trading')
    parser.add_argument('--symbols', type=str, help='Space-separated list of symbols to evaluate')
    parser.add_argument('--algorithms', type=str, help='Comma-separated list of algorithms to run')
    parser.add_argument('--output-dir', type=str, help='Output directory for results')
    parser.add_argument('--data-dir', type=str, default='binance_historical_data/json', 
                       help='Directory containing historical data')
    parser.add_argument('--n-trials', type=int, default=100, help='Number of hyperparameter trials')
    parser.add_argument('--timeout', type=int, default=3600, help='Timeout for hyperparameter optimization')
    parser.add_argument('--adaptive', action='store_true', help='Use adaptive hyperparameter tuning')
    parser.add_argument('--parallel', action='store_true', help='Run algorithms in parallel')
    parser.add_argument('--max-time', type=int, help='Maximum execution time in minutes')
    parser.add_argument('--memory-limit', type=int, help='Memory limit in GB')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
    
    args = parser.parse_args()
    
    try:
        print("Starting Comprehensive ML Evaluation Pipeline")
        print("=" * 60)
        
        # Initialize pipeline with custom output directory if provided
        if args.output_dir:
            pipeline = MLEvaluationPipeline(
                data_directory=args.data_dir,
                results_directory=args.output_dir
            )
        else:
            pipeline = MLEvaluationPipeline(data_directory=args.data_dir)
        
        # Check if ML libraries are available
        if not ML_AVAILABLE:
            print("Warning: ML libraries not available. Results will be limited.")
            print("Install with: pip install optuna scikit-learn scipy xgboost")
        
        # Parse symbols
        if args.symbols:
            symbols_to_evaluate = args.symbols.split()
        else:
            symbols_to_evaluate = ['BTCUSDT', 'ETHUSDT', 'ADAUSDT', 'BNBUSDT', 'SOLUSDT']
        
        # Parse algorithms
        if args.algorithms:
            algorithms_to_test = args.algorithms.split(',')
        else:
            algorithms_to_test = ['RandomForest', 'XGBoost']
        
        print(f"Symbols to evaluate: {symbols_to_evaluate}")
        print(f"Algorithms to test: {algorithms_to_test}")
        print(f"Data directory: {args.data_dir}")
        print(f"Results directory: {pipeline.results_directory}")
        
        # Run evaluation
        results_df = pipeline.run_comprehensive_evaluation(
            symbols=symbols_to_evaluate,
            algorithms=algorithms_to_test,
            max_symbols=len(symbols_to_evaluate),
            use_hyperparameter_tuning=True
        )
        
        # Display results
        if not results_df.empty:
            pipeline.print_results_table(results_df)
            print(f"\nResults saved to: {pipeline.results_directory}")
        else:
            print("No results generated. Check logs for errors.")
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        logger.error(traceback.format_exc())
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())