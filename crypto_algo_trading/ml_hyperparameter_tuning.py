"""
Advanced Hyperparameter Tuning Module for ML-based Crypto Trading

This module provides advanced hyperparameter tuning capabilities using various
optimization algorithms including Optuna, Grid Search, and Random Search
specifically designed for cryptocurrency trading models.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
import logging
from datetime import datetime
import json

try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    optuna = None

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .ml_models import ModelValidator, PerformanceTracker
from .ml_features import FeatureEngineer

logger = logging.getLogger(__name__)


class OptunaTuner:
    """
    Advanced hyperparameter tuning using Optuna optimization.
    
    Uses Tree-structured Parzen Estimator (TPE) and pruning for efficient
    hyperparameter optimization specifically for trading models.
    """
    
    def __init__(self, 
                 n_trials: int = 100,
                 timeout: Optional[int] = None,
                 n_jobs: int = 1,
                 random_state: int = 42,
                 storage: Optional[str] = None,
                 study_name: Optional[str] = None):
        """
        Initialize Optuna tuner.
        
        Args:
            n_trials: Number of optimization trials
            timeout: Timeout in seconds (None for no timeout)
            n_jobs: Number of parallel jobs
            random_state: Random state for reproducibility
            storage: Database URL for study persistence
            study_name: Name of the optimization study
        """
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna not available. Install with: pip install optuna")
        
        self.n_trials = n_trials
        self.timeout = timeout
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.storage = storage
        self.study_name = study_name or f"crypto_trading_study_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Initialize components
        self.validator = ModelValidator(n_splits=5)
        self.performance_tracker = PerformanceTracker()
        
        self.best_params = None
        self.best_score = None
        self.study = None
        
    def _create_study(self, direction: str = 'maximize') -> optuna.Study:
        """Create Optuna study with appropriate configuration."""
        sampler = TPESampler(seed=self.random_state)
        pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        
        study = optuna.create_study(
            direction=direction,
            sampler=sampler,
            pruner=pruner,
            storage=self.storage,
            study_name=self.study_name,
            load_if_exists=True
        )
        
        return study
    
    def tune_random_forest(self, X: pd.DataFrame, y: pd.Series, 
                          scoring: str = 'accuracy') -> Tuple[Dict, float]:
        """
        Tune Random Forest hyperparameters.
        
        Args:
            X: Features
            y: Targets
            scoring: Scoring metric
        
        Returns:
            Tuple of (best_params, best_score)
        """
        def objective(trial):
            # Suggest hyperparameters
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 30),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
                'random_state': self.random_state
            }
            
            # Create model
            from sklearn.ensemble import RandomForestClassifier
            model = RandomForestClassifier(**params)
            
            # Validate model
            try:
                validation_results = self.validator.validate_classification_model(model, X, y)
                score = validation_results[scoring]
                
                # Report intermediate results for pruning
                trial.report(score, step=0)
                
                if trial.should_prune():
                    raise optuna.TrialPruned()
                
                return score
                
            except Exception as e:
                logger.warning(f"Trial failed: {e}")
                return 0.0
        
        # Create and run study
        self.study = self._create_study(direction='maximize')
        self.study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout, n_jobs=self.n_jobs)
        
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value
        
        logger.info(f"Random Forest tuning completed. Best score: {self.best_score:.4f}")
        logger.info(f"Best parameters: {self.best_params}")
        
        return self.best_params, self.best_score
    
    def tune_xgboost(self, X: pd.DataFrame, y: pd.Series, 
                     scoring: str = 'accuracy') -> Tuple[Dict, float]:
        """
        Tune XGBoost hyperparameters.
        
        Args:
            X: Features
            y: Targets
            scoring: Scoring metric
        
        Returns:
            Tuple of (best_params, best_score)
        """
        def objective(trial):
            # Suggest hyperparameters
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                'random_state': self.random_state,
                'n_jobs': -1,
                'eval_metric': 'mlogloss',
                'use_label_encoder': False
            }
            
            # Create model
            try:
                import xgboost as xgb
                # Convert targets to positive integers for XGBoost
                y_mapped = y + 1  # -1,0,1 -> 0,1,2
                model = xgb.XGBClassifier(**params)
                
                # Validate model
                validation_results = self.validator.validate_classification_model(model, X, y_mapped)
                score = validation_results[scoring]
                
                # Report intermediate results for pruning
                trial.report(score, step=0)
                
                if trial.should_prune():
                    raise optuna.TrialPruned()
                
                return score
                
            except Exception as e:
                logger.warning(f"XGBoost trial failed: {e}")
                return 0.0
        
        # Create and run study
        self.study = self._create_study(direction='maximize')
        self.study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout, n_jobs=self.n_jobs)
        
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value
        
        logger.info(f"XGBoost tuning completed. Best score: {self.best_score:.4f}")
        logger.info(f"Best parameters: {self.best_params}")
        
        return self.best_params, self.best_score
    
    def tune_lightgbm(self, X: pd.DataFrame, y: pd.Series, 
                      scoring: str = 'accuracy') -> Tuple[Dict, float]:
        """
        Tune LightGBM hyperparameters.
        
        Args:
            X: Features
            y: Targets
            scoring: Scoring metric
        
        Returns:
            Tuple of (best_params, best_score)
        """
        def objective(trial):
            # Suggest hyperparameters
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 10, 300),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'random_state': self.random_state,
                'n_jobs': -1,
                'verbose': -1
            }
            
            # Create model
            try:
                import lightgbm as lgb
                # Convert targets to positive integers for LightGBM
                y_mapped = y + 1  # -1,0,1 -> 0,1,2
                model = lgb.LGBMClassifier(**params)
                
                # Validate model
                validation_results = self.validator.validate_classification_model(model, X, y_mapped)
                score = validation_results[scoring]
                
                # Report intermediate results for pruning
                trial.report(score, step=0)
                
                if trial.should_prune():
                    raise optuna.TrialPruned()
                
                return score
                
            except Exception as e:
                logger.warning(f"LightGBM trial failed: {e}")
                return 0.0
        
        # Create and run study
        self.study = self._create_study(direction='maximize')
        self.study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout, n_jobs=self.n_jobs)
        
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value
        
        logger.info(f"LightGBM tuning completed. Best score: {self.best_score:.4f}")
        logger.info(f"Best parameters: {self.best_params}")
        
        return self.best_params, self.best_score
    
    def tune_lstm(self, X_sequences: np.ndarray, y_sequences: np.ndarray,
                  input_shape: Tuple[int, int], scoring: str = 'accuracy') -> Tuple[Dict, float]:
        """
        Tune LSTM hyperparameters.
        
        Args:
            X_sequences: Input sequences
            y_sequences: Target sequences
            input_shape: Shape of input sequences
            scoring: Scoring metric
        
        Returns:
            Tuple of (best_params, best_score)
        """
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
            from tensorflow.keras.optimizers import Adam
            from tensorflow.keras.callbacks import EarlyStopping
            from sklearn.model_selection import train_test_split
        except ImportError:
            raise ImportError("TensorFlow not available for LSTM tuning")
        
        def objective(trial):
            # Suggest hyperparameters
            params = {
                'lstm_units_1': trial.suggest_int('lstm_units_1', 20, 100),
                'lstm_units_2': trial.suggest_int('lstm_units_2', 10, 50),
                'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
                'dense_units': trial.suggest_int('dense_units', 10, 50),
                'learning_rate': trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True),
                'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64])
            }
            
            try:
                # Create model
                model = Sequential()
                model.add(LSTM(params['lstm_units_1'], return_sequences=True, input_shape=input_shape))
                model.add(Dropout(params['dropout_rate']))
                model.add(BatchNormalization())
                model.add(LSTM(params['lstm_units_2'], return_sequences=False))
                model.add(Dropout(params['dropout_rate']))
                model.add(BatchNormalization())
                model.add(Dense(params['dense_units'], activation='relu'))
                model.add(Dropout(params['dropout_rate']))
                model.add(Dense(3, activation='softmax'))  # 3 classes: sell, hold, buy
                
                model.compile(
                    optimizer=Adam(learning_rate=params['learning_rate']),
                    loss='categorical_crossentropy',
                    metrics=['accuracy']
                )
                
                # Split data
                X_train, X_val, y_train, y_val = train_test_split(
                    X_sequences, y_sequences, test_size=0.2, random_state=self.random_state
                )
                
                # Early stopping callback
                early_stopping = EarlyStopping(
                    monitor='val_accuracy',
                    patience=10,
                    restore_best_weights=True
                )
                
                # Train model
                history = model.fit(
                    X_train, y_train,
                    batch_size=params['batch_size'],
                    epochs=50,
                    validation_data=(X_val, y_val),
                    callbacks=[early_stopping],
                    verbose=0
                )
                
                # Get best validation score
                best_val_accuracy = max(history.history['val_accuracy'])
                
                # Clean up memory
                del model
                tf.keras.backend.clear_session()
                
                return best_val_accuracy
                
            except Exception as e:
                logger.warning(f"LSTM trial failed: {e}")
                tf.keras.backend.clear_session()
                return 0.0
        
        # Create and run study
        self.study = self._create_study(direction='maximize')
        self.study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout)
        
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value
        
        logger.info(f"LSTM tuning completed. Best score: {self.best_score:.4f}")
        logger.info(f"Best parameters: {self.best_params}")
        
        return self.best_params, self.best_score
    
    def get_optimization_history(self) -> pd.DataFrame:
        """Get optimization history as DataFrame."""
        if self.study is None:
            return pd.DataFrame()
        
        trials_df = self.study.trials_dataframe()
        return trials_df
    
    def plot_optimization_history(self, save_path: Optional[str] = None):
        """Plot optimization history."""
        if self.study is None:
            logger.warning("No study available for plotting")
            return
        
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Optimization History', 'Parameter Importances', 
                               'Parallel Coordinate Plot', 'Slice Plot'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"colspan": 2}, None]]
            )
            
            # Optimization history
            trials = self.study.trials
            values = [trial.value for trial in trials if trial.value is not None]
            
            fig.add_trace(
                go.Scatter(y=values, mode='lines+markers', name='Trial Value'),
                row=1, col=1
            )
            
            # Best value line
            best_values = np.maximum.accumulate(values)
            fig.add_trace(
                go.Scatter(y=best_values, mode='lines', name='Best Value'),
                row=1, col=1
            )
            
            # Parameter importances
            if len(trials) > 10:
                try:
                    importances = optuna.importance.get_param_importances(self.study)
                    params = list(importances.keys())
                    importance_values = list(importances.values())
                    
                    fig.add_trace(
                        go.Bar(x=importance_values, y=params, orientation='h', 
                               name='Parameter Importance'),
                        row=1, col=2
                    )
                except Exception as e:
                    logger.warning(f"Could not plot parameter importances: {e}")
            
            fig.update_layout(
                title=f"Hyperparameter Optimization Results - {self.study_name}",
                height=800
            )
            
            if save_path:
                fig.write_html(save_path)
                logger.info(f"Optimization plots saved to {save_path}")
            else:
                fig.show()
                
        except ImportError:
            logger.warning("Plotly not available for plotting. Install with: pip install plotly")
        except Exception as e:
            logger.error(f"Error plotting optimization history: {e}")
    
    def save_study(self, filepath: str):
        """Save study results to file."""
        if self.study is None:
            logger.warning("No study to save")
            return
        
        study_data = {
            'study_name': self.study_name,
            'best_params': self.best_params,
            'best_score': self.best_score,
            'n_trials': len(self.study.trials),
            'trials': []
        }
        
        for trial in self.study.trials:
            trial_data = {
                'number': trial.number,
                'value': trial.value,
                'params': trial.params,
                'state': trial.state.name
            }
            study_data['trials'].append(trial_data)
        
        with open(filepath, 'w') as f:
            json.dump(study_data, f, indent=2, default=str)
        
        logger.info(f"Study saved to {filepath}")


class TradingSpecificTuner:
    """
    Specialized tuner for trading-specific metrics and constraints.
    
    Incorporates trading-specific objectives like Sharpe ratio, maximum drawdown,
    and risk-adjusted returns into hyperparameter optimization.
    """
    
    def __init__(self, 
                 feature_engineer: FeatureEngineer,
                 initial_balance: float = 10000.0,
                 transaction_cost: float = 0.001,
                 risk_free_rate: float = 0.02):
        """
        Initialize trading-specific tuner.
        
        Args:
            feature_engineer: Feature engineering instance
            initial_balance: Initial trading balance
            transaction_cost: Transaction cost per trade
            risk_free_rate: Risk-free rate for Sharpe ratio calculation
        """
        self.feature_engineer = feature_engineer
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.risk_free_rate = risk_free_rate
        
        self.validator = ModelValidator(n_splits=3)  # Fewer splits for speed
        
    def _calculate_trading_metrics(self, signals: pd.Series, prices: pd.Series) -> Dict[str, float]:
        """
        Calculate trading-specific performance metrics.
        
        Args:
            signals: Trading signals
            prices: Price series
        
        Returns:
            Dictionary of trading metrics
        """
        # Simple backtesting
        returns = []
        position = 0
        balance = self.initial_balance
        entry_price = 0
        
        for i in range(1, len(signals)):
            signal = signals.iloc[i]
            price = prices.iloc[i]
            prev_price = prices.iloc[i-1]
            
            if signal == 1 and position <= 0:  # Buy signal
                if position == -1:  # Close short
                    returns.append((entry_price - price) / entry_price)
                position = 1
                entry_price = price
                balance -= self.transaction_cost * balance
                
            elif signal == -1 and position >= 0:  # Sell signal
                if position == 1:  # Close long
                    returns.append((price - entry_price) / entry_price)
                position = -1
                entry_price = price
                balance -= self.transaction_cost * balance
        
        if not returns:
            return {'sharpe_ratio': 0.0, 'total_return': 0.0, 'max_drawdown': 0.0, 'win_rate': 0.0}
        
        returns = np.array(returns)
        
        # Calculate metrics
        total_return = np.sum(returns)
        sharpe_ratio = (np.mean(returns) * 252 - self.risk_free_rate) / (np.std(returns) * np.sqrt(252)) if np.std(returns) > 0 else 0
        
        # Maximum drawdown
        cumulative_returns = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = np.min(drawdown)
        
        # Win rate
        win_rate = np.sum(returns > 0) / len(returns)
        
        return {
            'sharpe_ratio': float(sharpe_ratio),
            'total_return': float(total_return),
            'max_drawdown': float(max_drawdown),
            'win_rate': float(win_rate)
        }
    
    def tune_for_trading_performance(self, model_class: Any, param_space: Dict,
                                   df: pd.DataFrame, n_trials: int = 50) -> Tuple[Dict, Dict]:
        """
        Tune hyperparameters for trading-specific performance metrics.
        
        Args:
            model_class: Model class to tune
            param_space: Parameter space for optimization
            df: OHLCV DataFrame
            n_trials: Number of optimization trials
        
        Returns:
            Tuple of (best_params, best_metrics)
        """
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna required for trading-specific tuning")
        
        # Prepare features and targets
        features_df, targets_df = self.feature_engineer.engineer_features(
            df, create_targets=True, target_type='classification'
        )
        
        target_col = 'target_1d'
        combined_df = pd.concat([features_df, targets_df[[target_col]]], axis=1).dropna()
        
        X = combined_df[features_df.columns]
        y = combined_df[target_col]
        prices = df['close'].loc[combined_df.index]
        
        # Fit feature scaler
        self.feature_engineer.fit_scaler(X)
        X_scaled = self.feature_engineer.transform_features(X)
        
        def objective(trial):
            # Suggest parameters
            params = {}
            for param_name, param_config in param_space.items():
                if param_config['type'] == 'int':
                    params[param_name] = trial.suggest_int(param_name, param_config['low'], param_config['high'])
                elif param_config['type'] == 'float':
                    params[param_name] = trial.suggest_float(
                        param_name, param_config['low'], param_config['high'],
                        log=param_config.get('log', False)
                    )
                elif param_config['type'] == 'categorical':
                    params[param_name] = trial.suggest_categorical(param_name, param_config['choices'])
            
            try:
                # Create and train model
                model = model_class(**params)
                
                # Use time series cross-validation
                tscv = TimeSeriesSplit(n_splits=3)
                
                all_signals = pd.Series(0, index=X.index)
                
                for train_idx, val_idx in tscv.split(X_scaled):
                    X_train, X_val = X_scaled.iloc[train_idx], X_scaled.iloc[val_idx]
                    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Predict
                    predictions = model.predict(X_val)
                    all_signals.iloc[val_idx] = predictions
                
                # Calculate trading metrics
                trading_metrics = self._calculate_trading_metrics(all_signals, prices)
                
                # Multi-objective optimization: combine Sharpe ratio and win rate
                score = trading_metrics['sharpe_ratio'] * 0.6 + trading_metrics['win_rate'] * 0.4
                
                # Penalize high drawdown
                if trading_metrics['max_drawdown'] < -0.2:  # More than 20% drawdown
                    score *= 0.5
                
                return score
                
            except Exception as e:
                logger.warning(f"Trading tuning trial failed: {e}")
                return -1.0
        
        # Create and run study
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        
        best_params = study.best_params
        best_score = study.best_value
        
        # Get detailed metrics for best parameters
        try:
            best_model = model_class(**best_params)
            
            # Train on full dataset
            best_model.fit(X_scaled, y)
            predictions = best_model.predict(X_scaled)
            
            best_metrics = self._calculate_trading_metrics(
                pd.Series(predictions, index=X.index), prices
            )
            best_metrics['optimization_score'] = best_score
            
        except Exception as e:
            logger.error(f"Error calculating final metrics: {e}")
            best_metrics = {'optimization_score': best_score}
        
        logger.info(f"Trading-specific tuning completed. Best score: {best_score:.4f}")
        logger.info(f"Best parameters: {best_params}")
        logger.info(f"Best trading metrics: {best_metrics}")
        
        return best_params, best_metrics