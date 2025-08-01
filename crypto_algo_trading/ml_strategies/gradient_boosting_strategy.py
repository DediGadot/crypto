"""
Gradient Boosting Strategy for Crypto Trading

This strategy uses XGBoost and LightGBM gradient boosting algorithms to make 
daily buy/sell/hold decisions. Gradient boosting is known for excellent performance
on tabular data and handles feature interactions well.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime, timedelta

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    xgb = None

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    lgb = None

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from ..strategies import BaseStrategy, Signal
from ..ml_features import FeatureEngineer
from ..ml_models import ModelManager, ModelValidator, HyperparameterTuner

logger = logging.getLogger(__name__)


class GradientBoostingStrategy(BaseStrategy):
    """
    Gradient Boosting-based trading strategy.
    
    Uses XGBoost or LightGBM to predict price movements and generate
    buy/sell/hold signals based on technical indicators and engineered features.
    """
    
    def __init__(self,
                 boosting_algorithm: str = 'xgboost',  # 'xgboost' or 'lightgbm'
                 n_estimators: int = 100,
                 max_depth: int = 6,
                 learning_rate: float = 0.1,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 reg_alpha: float = 0.0,
                 reg_lambda: float = 1.0,
                 random_state: int = 42,
                 n_jobs: int = -1,
                 train_window: int = 500,
                 retrain_frequency: int = 30,
                 confidence_threshold: float = 0.6,
                 use_hyperparameter_tuning: bool = False,
                 models_dir: str = "models/gradient_boosting"):
        """
        Initialize Gradient Boosting Strategy.
        
        Args:
            boosting_algorithm: 'xgboost' or 'lightgbm'
            n_estimators: Number of boosting rounds
            max_depth: Maximum depth of trees
            learning_rate: Learning rate
            subsample: Subsample ratio of training instances
            colsample_bytree: Subsample ratio of features
            reg_alpha: L1 regularization term
            reg_lambda: L2 regularization term
            random_state: Random state for reproducibility
            n_jobs: Number of parallel jobs
            train_window: Number of historical periods for training
            retrain_frequency: Frequency of model retraining (in days)
            confidence_threshold: Minimum confidence for signal generation
            use_hyperparameter_tuning: Whether to use hyperparameter tuning
            models_dir: Directory to save models
        """
        super().__init__(f"Gradient Boosting Strategy ({boosting_algorithm.upper()})")
        
        # Validate algorithm availability
        if boosting_algorithm == 'xgboost' and not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost not available. Install with: pip install xgboost")
        elif boosting_algorithm == 'lightgbm' and not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not available. Install with: pip install lightgbm")
        elif boosting_algorithm not in ['xgboost', 'lightgbm']:
            raise ValueError("boosting_algorithm must be 'xgboost' or 'lightgbm'")
        
        # Model parameters
        self.boosting_algorithm = boosting_algorithm
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs
        
        # Strategy parameters
        self.train_window = train_window
        self.retrain_frequency = retrain_frequency
        self.confidence_threshold = confidence_threshold
        self.use_hyperparameter_tuning = use_hyperparameter_tuning
        
        # Initialize components
        self.feature_engineer = FeatureEngineer(
            lookback_periods=[5, 10, 20, 50],
            target_periods=[1],  # Next day prediction
            scale_features=True,
            scaler_type='standard'
        )
        
        self.model_manager = ModelManager(models_dir)
        self.model_validator = ModelValidator(n_splits=5)
        self.tuner = HyperparameterTuner(cv_folds=3, scoring='accuracy')
        
        # Model state
        self.model = None
        self.last_training_date = None
        self.feature_names = []
        self.training_history = []
        
        logger.info(f"Initialized {self.name} with {n_estimators} estimators")
    
    def _create_model(self) -> Any:
        """Create gradient boosting model with current parameters."""
        if self.boosting_algorithm == 'xgboost':
            return xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                reg_alpha=self.reg_alpha,
                reg_lambda=self.reg_lambda,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                eval_metric='mlogloss',
                use_label_encoder=False
            )
        else:  # lightgbm
            return lgb.LGBMClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                reg_alpha=self.reg_alpha,
                reg_lambda=self.reg_lambda,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                verbose=-1
            )
    
    def _get_hyperparameter_grid(self) -> Dict[str, List]:
        """Get hyperparameter grid for tuning."""
        if self.boosting_algorithm == 'xgboost':
            return {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'reg_alpha': [0.0, 0.1, 1.0],
                'reg_lambda': [0.1, 1.0, 10.0]
            }
        else:  # lightgbm
            return {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'reg_alpha': [0.0, 0.1, 1.0],
                'reg_lambda': [0.1, 1.0, 10.0]
            }
    
    def _prepare_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare training data with features and targets.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            Tuple of (features, targets)
        """
        logger.info("Preparing training data...")
        
        # Engineer features
        features_df, targets_df = self.feature_engineer.engineer_features(
            df, create_targets=True, target_type='classification'
        )
        
        # Use 1-day ahead target
        target_col = 'target_1d'
        if target_col not in targets_df.columns:
            raise ValueError(f"Target column {target_col} not found")
        
        # Combine features and targets, drop NaN values
        combined_df = pd.concat([features_df, targets_df[[target_col]]], axis=1).dropna()
        
        if len(combined_df) < 100:
            raise ValueError(f"Insufficient training data: {len(combined_df)} samples")
        
        features = combined_df[features_df.columns]
        targets = combined_df[target_col]
        
        # Convert targets to positive integers for gradient boosting
        # Map: -1 (sell) -> 0, 0 (hold) -> 1, 1 (buy) -> 2
        targets_mapped = targets + 1
        
        # Store feature names
        self.feature_names = features.columns.tolist()
        
        logger.info(f"Prepared {len(features)} samples with {len(features.columns)} features")
        logger.info(f"Target distribution: {targets_mapped.value_counts().to_dict()}")
        
        return features, targets_mapped
    
    def _train_model(self, features: pd.DataFrame, targets: pd.Series) -> Any:
        """
        Train gradient boosting model.
        
        Args:
            features: Training features
            targets: Training targets
        
        Returns:
            Trained model
        """
        logger.info(f"Training {self.boosting_algorithm.upper()} model...")
        
        if self.use_hyperparameter_tuning:
            logger.info("Performing hyperparameter tuning...")
            model, tuning_results = self.tuner.grid_search(
                self._create_model(),
                self._get_hyperparameter_grid(),
                features,
                targets
            )
            logger.info(f"Best parameters: {tuning_results['best_params']}")
        else:
            model = self._create_model()
            
            # For early stopping, split into train/validation
            X_train, X_val, y_train, y_val = train_test_split(
                features, targets, test_size=0.2, random_state=self.random_state,
                stratify=targets if len(targets.unique()) > 1 else None
            )
            
            if self.boosting_algorithm == 'xgboost':
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    early_stopping_rounds=20,
                    verbose=False
                )
            else:  # lightgbm
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
                )
        
        # Validate model
        logger.info("Validating model...")
        validation_results = self.model_validator.validate_classification_model(
            model, features, targets
        )
        
        logger.info(f"Validation accuracy: {validation_results['accuracy']:.4f} ± {validation_results['accuracy_std']:.4f}")
        logger.info(f"Validation F1-score: {validation_results['f1_score']:.4f} ± {validation_results['f1_score_std']:.4f}")
        
        # Save model
        model_id = self.model_manager.save_model(
            model=model,
            model_name=f"{self.boosting_algorithm}_{datetime.now().strftime('%Y%m%d')}",
            model_type="gradient_boosting",
            performance_metrics=validation_results,
            feature_names=self.feature_names,
            hyperparameters={
                'boosting_algorithm': self.boosting_algorithm,
                'n_estimators': self.n_estimators,
                'max_depth': self.max_depth,
                'learning_rate': self.learning_rate,
                'subsample': self.subsample,
                'colsample_bytree': self.colsample_bytree,
                'reg_alpha': self.reg_alpha,
                'reg_lambda': self.reg_lambda
            },
            additional_info={
                'train_window': self.train_window,
                'training_samples': len(features),
                'feature_count': len(features.columns)
            }
        )
        
        # Store training history
        self.training_history.append({
            'timestamp': datetime.now(),
            'model_id': model_id,
            'samples': len(features),
            'features': len(features.columns),
            'accuracy': validation_results['accuracy'],
            'f1_score': validation_results['f1_score']
        })
        
        logger.info(f"Model trained and saved with ID: {model_id}")
        return model
    
    def _should_retrain(self, current_date: datetime) -> bool:
        """Check if model should be retrained."""
        if self.model is None or self.last_training_date is None:
            return True
        
        days_since_training = (current_date - self.last_training_date).days
        return days_since_training >= self.retrain_frequency
    
    def _load_best_model(self) -> Optional[Any]:
        """Load the best available model."""
        best_model_id = self.model_manager.get_best_model('gradient_boosting', 'accuracy')
        
        if best_model_id:
            model, metadata = self.model_manager.load_model(best_model_id)
            self.feature_names = metadata.get('feature_names', [])
            logger.info(f"Loaded best model: {best_model_id}")
            return model
        
        return None
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals using gradient boosting model.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            Series with trading signals
        """
        logger.info(f"Generating signals for {self.name}")
        
        if len(df) < self.train_window:
            logger.warning(f"Insufficient data for training: {len(df)} < {self.train_window}")
            return pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Check if we need to retrain
        current_date = df.index[-1] if hasattr(df.index, 'to_pydatetime') else datetime.now()
        
        if self._should_retrain(current_date):
            try:
                # Prepare training data
                train_df = df.iloc[-self.train_window:].copy()
                features, targets = self._prepare_training_data(train_df)
                
                # Fit feature scaler
                self.feature_engineer.fit_scaler(features)
                features_scaled = self.feature_engineer.transform_features(features)
                
                # Train model
                self.model = self._train_model(features_scaled, targets)
                self.last_training_date = current_date
                
            except Exception as e:
                logger.error(f"Error training model: {e}")
                # Try to load existing model
                self.model = self._load_best_model()
                if self.model is None:
                    logger.error("No model available for prediction")
                    return pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Load model if not available
        if self.model is None:
            self.model = self._load_best_model()
            if self.model is None:
                logger.error("No model available for prediction")
                return pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Generate predictions
        try:
            # Engineer features for entire dataset
            features_df, _ = self.feature_engineer.engineer_features(
                df, create_targets=False
            )
            
            # Transform features
            features_scaled = self.feature_engineer.transform_features(features_df)
            
            # Make predictions
            signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
            
            # Only predict where we have valid features
            valid_mask = ~features_scaled.isna().any(axis=1)
            
            if valid_mask.sum() > 0:
                # Predict probabilities
                probabilities = self.model.predict_proba(features_scaled[valid_mask])
                predictions = self.model.predict(features_scaled[valid_mask])
                
                # Apply confidence threshold
                for i, (idx, pred, probs) in enumerate(zip(
                    features_scaled[valid_mask].index, predictions, probabilities
                )):
                    max_prob = np.max(probs)
                    
                    if max_prob >= self.confidence_threshold:
                        # Map back from positive integers to signals
                        # 0 -> -1 (sell), 1 -> 0 (hold), 2 -> 1 (buy)
                        signal_map = {0: Signal.SELL.value, 1: Signal.HOLD.value, 2: Signal.BUY.value}
                        signals[idx] = signal_map.get(pred, Signal.HOLD.value)
                
                logger.info(f"Generated {(signals == Signal.BUY.value).sum()} buy signals and "
                           f"{(signals == Signal.SELL.value).sum()} sell signals")
            else:
                logger.warning("No valid features for prediction")
        
        except Exception as e:
            logger.error(f"Error generating predictions: {e}")
            signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Store signals and calculate positions
        self.signals = signals
        self.positions = self.calculate_positions(signals)
        
        return signals
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Get feature importance from the current model.
        
        Returns:
            DataFrame with feature importance or None if no model
        """
        if self.model is None or not self.feature_names:
            return None
        
        if self.boosting_algorithm == 'xgboost':
            importance = self.model.feature_importances_
        else:  # lightgbm
            importance = self.model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def get_model_stats(self) -> Dict:
        """Get model-specific statistics."""
        base_stats = self.get_strategy_stats()
        
        model_stats = {
            'model_type': f'Gradient Boosting ({self.boosting_algorithm.upper()})',
            'boosting_algorithm': self.boosting_algorithm,
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
            'train_window': self.train_window,
            'retrain_frequency': self.retrain_frequency,
            'confidence_threshold': self.confidence_threshold,
            'last_training_date': self.last_training_date,
            'training_history_count': len(self.training_history),
            'feature_count': len(self.feature_names)
        }
        
        # Add feature importance if available
        feature_importance = self.get_feature_importance()
        if feature_importance is not None:
            model_stats['top_features'] = feature_importance.head(10).to_dict('records')
        
        # Add latest training metrics
        if self.training_history:
            latest_training = self.training_history[-1]
            model_stats['latest_training'] = {
                'accuracy': latest_training['accuracy'],
                'f1_score': latest_training['f1_score'],
                'samples': latest_training['samples']
            }
        
        base_stats.update(model_stats)
        return base_stats
    
    def predict_next_day(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Predict next day's signal with confidence scores.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            Dictionary with prediction details
        """
        if self.model is None:
            self.model = self._load_best_model()
            if self.model is None:
                return {
                    'signal': Signal.HOLD.value,
                    'confidence': 0.0,
                    'probabilities': None,
                    'error': 'No model available'
                }
        
        try:
            # Engineer features for the last available data
            features_df, _ = self.feature_engineer.engineer_features(df, create_targets=False)
            features_scaled = self.feature_engineer.transform_features(features_df)
            
            # Get the last valid row
            last_valid_idx = features_scaled.dropna().index[-1]
            last_features = features_scaled.loc[last_valid_idx:last_valid_idx]
            
            # Make prediction
            probabilities = self.model.predict_proba(last_features)[0]
            prediction = self.model.predict(last_features)[0]
            confidence = np.max(probabilities)
            
            # Map prediction back to signal
            signal_map = {0: Signal.SELL.value, 1: Signal.HOLD.value, 2: Signal.BUY.value}
            signal = signal_map.get(prediction, Signal.HOLD.value)
            
            # Apply confidence threshold
            if confidence < self.confidence_threshold:
                signal = Signal.HOLD.value
            
            return {
                'signal': signal,
                'confidence': float(confidence),
                'probabilities': {
                    'sell': float(probabilities[0]),   # 0 class (mapped from -1)
                    'hold': float(probabilities[1]),   # 1 class (mapped from 0)
                    'buy': float(probabilities[2])     # 2 class (mapped from 1)
                },
                'raw_prediction': int(prediction),
                'timestamp': last_valid_idx
            }
            
        except Exception as e:
            logger.error(f"Error in next day prediction: {e}")
            return {
                'signal': Signal.HOLD.value,
                'confidence': 0.0,
                'probabilities': None,
                'error': str(e)
            }