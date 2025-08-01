"""
Random Forest Strategy for Crypto Trading

This strategy uses Random Forest classifier to make daily buy/sell/hold decisions
based on engineered features from OHLCV data. Random Forest was shown to be the
best performing algorithm in recent crypto trading research (arXiv:2407.18334).
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime, timedelta

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from ..strategies import BaseStrategy, Signal
from ..ml_features import FeatureEngineer
from ..ml_models import ModelManager, ModelValidator, HyperparameterTuner

logger = logging.getLogger(__name__)


class RandomForestStrategy(BaseStrategy):
    """
    Random Forest-based trading strategy.
    
    Uses Random Forest classifier to predict price movements and generate
    buy/sell/hold signals based on technical indicators and engineered features.
    """
    
    def __init__(self,
                 n_estimators: int = 100,
                 max_depth: Optional[int] = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 max_features: str = 'sqrt',
                 bootstrap: bool = True,
                 random_state: int = 42,
                 n_jobs: int = -1,
                 train_window: int = 500,
                 retrain_frequency: int = 30,
                 confidence_threshold: float = 0.6,
                 use_hyperparameter_tuning: bool = False,
                 models_dir: str = "models/random_forest"):
        """
        Initialize Random Forest Strategy.
        
        Args:
            n_estimators: Number of trees in the forest
            max_depth: Maximum depth of trees
            min_samples_split: Minimum samples required to split node
            min_samples_leaf: Minimum samples required at leaf node
            max_features: Number of features to consider for best split
            bootstrap: Whether to use bootstrap samples
            random_state: Random state for reproducibility
            n_jobs: Number of parallel jobs
            train_window: Number of historical periods for training
            retrain_frequency: Frequency of model retraining (in days)
            confidence_threshold: Minimum confidence for signal generation
            use_hyperparameter_tuning: Whether to use hyperparameter tuning
            models_dir: Directory to save models
        """
        super().__init__("Random Forest Strategy")
        
        # Model parameters
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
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
    
    def _create_model(self) -> RandomForestClassifier:
        """Create Random Forest model with current parameters."""
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            random_state=self.random_state,
            n_jobs=self.n_jobs
        )
    
    def _get_hyperparameter_grid(self) -> Dict[str, List]:
        """Get hyperparameter grid for tuning."""
        return {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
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
        
        # Store feature names
        self.feature_names = features.columns.tolist()
        
        logger.info(f"Prepared {len(features)} samples with {len(features.columns)} features")
        logger.info(f"Target distribution: {targets.value_counts().to_dict()}")
        
        return features, targets
    
    def _train_model(self, features: pd.DataFrame, targets: pd.Series) -> RandomForestClassifier:
        """
        Train Random Forest model.
        
        Args:
            features: Training features
            targets: Training targets
        
        Returns:
            Trained model
        """
        logger.info("Training Random Forest model...")
        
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
            model.fit(features, targets)
        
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
            model_name=f"random_forest_{datetime.now().strftime('%Y%m%d')}",
            model_type="random_forest",
            performance_metrics=validation_results,
            feature_names=self.feature_names,
            hyperparameters={
                'n_estimators': self.n_estimators,
                'max_depth': self.max_depth,
                'min_samples_split': self.min_samples_split,
                'min_samples_leaf': self.min_samples_leaf,
                'max_features': self.max_features,
                'bootstrap': self.bootstrap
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
    
    def _load_best_model(self) -> Optional[RandomForestClassifier]:
        """Load the best available model."""
        best_model_id = self.model_manager.get_best_model('random_forest', 'accuracy')
        
        if best_model_id:
            model, metadata = self.model_manager.load_model(best_model_id)
            self.feature_names = metadata.get('feature_names', [])
            logger.info(f"Loaded best model: {best_model_id}")
            return model
        
        return None
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals using Random Forest model.
        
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
                        if pred == 1:  # Buy signal
                            signals[idx] = Signal.BUY.value
                        elif pred == -1:  # Sell signal
                            signals[idx] = Signal.SELL.value
                        # pred == 0 remains HOLD
                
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
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def get_model_stats(self) -> Dict:
        """Get model-specific statistics."""
        base_stats = self.get_strategy_stats()
        
        model_stats = {
            'model_type': 'Random Forest',
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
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
    
    def save_strategy_state(self, filepath: str):
        """Save strategy state to file."""
        import pickle
        
        state = {
            'feature_engineer': self.feature_engineer,
            'last_training_date': self.last_training_date,
            'feature_names': self.feature_names,
            'training_history': self.training_history,
            'strategy_params': {
                'n_estimators': self.n_estimators,
                'max_depth': self.max_depth,
                'min_samples_split': self.min_samples_split,
                'min_samples_leaf': self.min_samples_leaf,
                'max_features': self.max_features,
                'bootstrap': self.bootstrap,
                'train_window': self.train_window,
                'retrain_frequency': self.retrain_frequency,
                'confidence_threshold': self.confidence_threshold
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        
        logger.info(f"Strategy state saved to {filepath}")
    
    def load_strategy_state(self, filepath: str):
        """Load strategy state from file."""
        import pickle
        
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        
        self.feature_engineer = state.get('feature_engineer', self.feature_engineer)
        self.last_training_date = state.get('last_training_date')
        self.feature_names = state.get('feature_names', [])
        self.training_history = state.get('training_history', [])
        
        # Update strategy parameters
        params = state.get('strategy_params', {})
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
        
        logger.info(f"Strategy state loaded from {filepath}")
    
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
            
            # Map prediction to signal
            signal = Signal.HOLD.value
            if confidence >= self.confidence_threshold:
                if prediction == 1:
                    signal = Signal.BUY.value
                elif prediction == -1:
                    signal = Signal.SELL.value
            
            return {
                'signal': signal,
                'confidence': float(confidence),
                'probabilities': {
                    'sell': float(probabilities[0]),  # -1 class
                    'hold': float(probabilities[1]),   # 0 class
                    'buy': float(probabilities[2])     # 1 class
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