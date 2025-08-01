"""
Ensemble Meta-Classifier Strategy for Crypto Trading

This strategy combines predictions from multiple ML models using a meta-classifier
to make final trading decisions. The meta-classifier learns how to best combine
the predictions from different base models for optimal performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime, timedelta

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, accuracy_score

from ..strategies import BaseStrategy, Signal
from ..ml_features import FeatureEngineer
from ..ml_models import ModelManager, ModelValidator, HyperparameterTuner
from .random_forest_strategy import RandomForestStrategy
from .gradient_boosting_strategy import GradientBoostingStrategy
from .lstm_strategy import LSTMStrategy

logger = logging.getLogger(__name__)


class EnsembleMetaStrategy(BaseStrategy):
    """
    Ensemble Meta-Classifier trading strategy.
    
    Uses multiple base ML models and a meta-classifier to combine their predictions
    for making final trading decisions. The meta-classifier learns the best way
    to weight and combine base model predictions.
    """
    
    def __init__(self,
                 base_models: Optional[List[str]] = None,
                 meta_classifier: str = 'random_forest',
                 meta_classifier_params: Optional[Dict] = None,
                 train_window: int = 1000,
                 retrain_frequency: int = 30,
                 confidence_threshold: float = 0.6,
                 use_base_features: bool = True,
                 base_model_weight: float = 0.7,
                 meta_feature_engineering: bool = True,
                 cross_validation_folds: int = 5,
                 models_dir: str = "models/ensemble"):
        """
        Initialize Ensemble Meta-Classifier Strategy.
        
        Args:
            base_models: List of base models to use ('random_forest', 'xgboost', 'lstm')
            meta_classifier: Type of meta-classifier ('random_forest', 'logistic', 'svm')
            meta_classifier_params: Parameters for meta-classifier
            train_window: Number of historical periods for training
            retrain_frequency: Frequency of model retraining (in days)
            confidence_threshold: Minimum confidence for signal generation
            use_base_features: Whether to include original features in meta-classifier
            base_model_weight: Weight for base model predictions vs raw features
            meta_feature_engineering: Whether to engineer additional meta-features
            cross_validation_folds: Number of CV folds for meta-classifier training
            models_dir: Directory to save models
        """
        super().__init__("Ensemble Meta-Classifier Strategy")
        
        # Default base models
        if base_models is None:
            base_models = ['random_forest', 'xgboost']  # Start with available models
        
        self.base_models = base_models
        self.meta_classifier_type = meta_classifier
        self.meta_classifier_params = meta_classifier_params or {}
        self.train_window = train_window
        self.retrain_frequency = retrain_frequency
        self.confidence_threshold = confidence_threshold
        self.use_base_features = use_base_features
        self.base_model_weight = base_model_weight
        self.meta_feature_engineering = meta_feature_engineering
        self.cross_validation_folds = cross_validation_folds
        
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
        
        # Initialize base models
        self.base_model_instances = {}
        self._initialize_base_models()
        
        # Meta-classifier state
        self.meta_classifier = None
        self.last_training_date = None
        self.feature_names = []
        self.meta_feature_names = []
        self.training_history = []
        
        logger.info(f"Initialized {self.name} with base models: {base_models}")
    
    def _initialize_base_models(self):
        """Initialize base model instances."""
        for model_name in self.base_models:
            try:
                if model_name == 'random_forest':
                    self.base_model_instances[model_name] = RandomForestStrategy(
                        train_window=self.train_window,
                        retrain_frequency=self.retrain_frequency,
                        models_dir=f"models/{model_name}"
                    )
                elif model_name == 'xgboost':
                    self.base_model_instances[model_name] = GradientBoostingStrategy(
                        boosting_algorithm='xgboost',
                        train_window=self.train_window,
                        retrain_frequency=self.retrain_frequency,
                        models_dir=f"models/{model_name}"
                    )
                elif model_name == 'lightgbm':
                    self.base_model_instances[model_name] = GradientBoostingStrategy(
                        boosting_algorithm='lightgbm',
                        train_window=self.train_window,
                        retrain_frequency=self.retrain_frequency,
                        models_dir=f"models/{model_name}"
                    )
                elif model_name == 'lstm':
                    self.base_model_instances[model_name] = LSTMStrategy(
                        train_window=self.train_window,
                        retrain_frequency=self.retrain_frequency,
                        models_dir=f"models/{model_name}"
                    )
                else:
                    logger.warning(f"Unknown base model: {model_name}")
                    
            except Exception as e:
                logger.error(f"Error initializing {model_name}: {e}")
    
    def _create_meta_classifier(self) -> Any:
        """Create meta-classifier with specified parameters."""
        if self.meta_classifier_type == 'random_forest':
            default_params = {
                'n_estimators': 100,
                'max_depth': 10,
                'random_state': 42,
                'n_jobs': -1
            }
            default_params.update(self.meta_classifier_params)
            return RandomForestClassifier(**default_params)
            
        elif self.meta_classifier_type == 'logistic':
            default_params = {
                'random_state': 42,
                'max_iter': 1000,
                'solver': 'liblinear'
            }
            default_params.update(self.meta_classifier_params)
            return LogisticRegression(**default_params)
            
        elif self.meta_classifier_type == 'svm':
            default_params = {
                'random_state': 42,
                'probability': True,
                'kernel': 'rbf'
            }
            default_params.update(self.meta_classifier_params)
            return SVC(**default_params)
            
        else:
            raise ValueError(f"Unknown meta-classifier type: {self.meta_classifier_type}")
    
    def _get_base_model_predictions(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Get predictions from all base models.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            DataFrame with base model predictions and probabilities
        """
        predictions_df = pd.DataFrame(index=df.index)
        
        for model_name, model_instance in self.base_model_instances.items():
            try:
                logger.info(f"Getting predictions from {model_name}")
                
                # Get signals from base model
                signals = model_instance.generate_signals(df)
                predictions_df[f'{model_name}_signal'] = signals
                
                # Try to get prediction probabilities if available
                try:
                    next_day_pred = model_instance.predict_next_day(df)
                    if 'probabilities' in next_day_pred and next_day_pred['probabilities']:
                        probs = next_day_pred['probabilities']
                        predictions_df[f'{model_name}_prob_buy'] = probs.get('buy', 0.33)
                        predictions_df[f'{model_name}_prob_hold'] = probs.get('hold', 0.33)
                        predictions_df[f'{model_name}_prob_sell'] = probs.get('sell', 0.33)
                        predictions_df[f'{model_name}_confidence'] = next_day_pred.get('confidence', 0.0)
                    else:
                        # Default probabilities if not available
                        predictions_df[f'{model_name}_prob_buy'] = 0.33
                        predictions_df[f'{model_name}_prob_hold'] = 0.33
                        predictions_df[f'{model_name}_prob_sell'] = 0.33
                        predictions_df[f'{model_name}_confidence'] = 0.0
                        
                except Exception as e:
                    logger.warning(f"Could not get probabilities from {model_name}: {e}")
                    # Use signal-based probabilities
                    buy_prob = (signals == Signal.BUY.value).astype(float)
                    sell_prob = (signals == Signal.SELL.value).astype(float)
                    hold_prob = (signals == Signal.HOLD.value).astype(float)
                    
                    predictions_df[f'{model_name}_prob_buy'] = buy_prob
                    predictions_df[f'{model_name}_prob_hold'] = hold_prob
                    predictions_df[f'{model_name}_prob_sell'] = sell_prob
                    predictions_df[f'{model_name}_confidence'] = np.maximum(
                        np.maximum(buy_prob, sell_prob), hold_prob
                    )
                
            except Exception as e:
                logger.error(f"Error getting predictions from {model_name}: {e}")
                # Fill with neutral values
                predictions_df[f'{model_name}_signal'] = Signal.HOLD.value
                predictions_df[f'{model_name}_prob_buy'] = 0.33
                predictions_df[f'{model_name}_prob_hold'] = 0.33
                predictions_df[f'{model_name}_prob_sell'] = 0.33
                predictions_df[f'{model_name}_confidence'] = 0.0
        
        return predictions_df
    
    def _engineer_meta_features(self, base_predictions: pd.DataFrame, 
                               original_features: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer additional meta-features from base model predictions.
        
        Args:
            base_predictions: Base model predictions
            original_features: Original engineered features
        
        Returns:
            DataFrame with meta-features
        """
        meta_features = pd.DataFrame(index=base_predictions.index)
        
        # Aggregate prediction features
        signal_cols = [col for col in base_predictions.columns if col.endswith('_signal')]
        prob_buy_cols = [col for col in base_predictions.columns if col.endswith('_prob_buy')]
        prob_sell_cols = [col for col in base_predictions.columns if col.endswith('_prob_sell')]
        confidence_cols = [col for col in base_predictions.columns if col.endswith('_confidence')]
        
        if signal_cols:
            # Consensus signals
            meta_features['consensus_buy'] = (base_predictions[signal_cols] == Signal.BUY.value).mean(axis=1)
            meta_features['consensus_sell'] = (base_predictions[signal_cols] == Signal.SELL.value).mean(axis=1)
            meta_features['consensus_hold'] = (base_predictions[signal_cols] == Signal.HOLD.value).mean(axis=1)
            
            # Signal agreement
            meta_features['signal_agreement'] = base_predictions[signal_cols].nunique(axis=1) == 1
            meta_features['signal_std'] = base_predictions[signal_cols].std(axis=1)
        
        if prob_buy_cols and prob_sell_cols:
            # Average probabilities
            meta_features['avg_prob_buy'] = base_predictions[prob_buy_cols].mean(axis=1)
            meta_features['avg_prob_sell'] = base_predictions[prob_sell_cols].mean(axis=1)
            
            # Probability disagreement
            meta_features['prob_buy_std'] = base_predictions[prob_buy_cols].std(axis=1)
            meta_features['prob_sell_std'] = base_predictions[prob_sell_cols].std(axis=1)
        
        if confidence_cols:
            # Confidence metrics
            meta_features['avg_confidence'] = base_predictions[confidence_cols].mean(axis=1)
            meta_features['min_confidence'] = base_predictions[confidence_cols].min(axis=1)
            meta_features['max_confidence'] = base_predictions[confidence_cols].max(axis=1)
            meta_features['confidence_std'] = base_predictions[confidence_cols].std(axis=1)
        
        # Time-based features
        for window in [3, 5, 10]:
            if len(meta_features) > window:
                # Rolling consensus
                if 'consensus_buy' in meta_features.columns:
                    meta_features[f'consensus_buy_ma_{window}'] = meta_features['consensus_buy'].rolling(window).mean()
                    meta_features[f'consensus_sell_ma_{window}'] = meta_features['consensus_sell'].rolling(window).mean()
                
                # Rolling confidence
                if 'avg_confidence' in meta_features.columns:
                    meta_features[f'avg_confidence_ma_{window}'] = meta_features['avg_confidence'].rolling(window).mean()
        
        # Combine with base predictions
        if self.use_base_features and original_features is not None:
            # Select most important original features (to avoid overfitting)
            n_original_features = min(20, len(original_features.columns))
            selected_features = original_features.iloc[:, :n_original_features]
            meta_features = pd.concat([meta_features, selected_features], axis=1)
        else:
            # Always include base model predictions
            meta_features = pd.concat([meta_features, base_predictions], axis=1)
        
        return meta_features
    
    def _prepare_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare training data for meta-classifier.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            Tuple of (meta_features, targets)
        """
        logger.info("Preparing meta-classifier training data...")
        
        # Get base model predictions
        base_predictions = self._get_base_model_predictions(df)
        
        # Engineer original features if needed
        original_features = None
        if self.use_base_features or self.meta_feature_engineering:
            features_df, targets_df = self.feature_engineer.engineer_features(
                df, create_targets=True, target_type='classification'
            )
            original_features = features_df
            
            # Use 1-day ahead target
            target_col = 'target_1d'
            if target_col not in targets_df.columns:
                raise ValueError(f"Target column {target_col} not found")
            targets = targets_df[target_col]
        else:
            # Create simple targets from price changes
            price_change = df['close'].pct_change().shift(-1)  # Next day return
            targets = pd.Series(0, index=df.index)  # Hold
            targets[price_change > 0.02] = 1   # Buy (2% threshold)
            targets[price_change < -0.02] = -1  # Sell (2% threshold)
        
        # Engineer meta-features
        if self.meta_feature_engineering:
            meta_features = self._engineer_meta_features(base_predictions, original_features)
        else:
            meta_features = base_predictions
            if self.use_base_features and original_features is not None:
                meta_features = pd.concat([meta_features, original_features], axis=1)
        
        # Combine and clean data
        combined_df = pd.concat([meta_features, targets], axis=1).dropna()
        
        if len(combined_df) < 100:
            raise ValueError(f"Insufficient training data: {len(combined_df)} samples")
        
        final_features = combined_df[meta_features.columns]
        final_targets = combined_df.iloc[:, -1]  # Last column is targets
        
        # Store feature names
        self.meta_feature_names = final_features.columns.tolist()
        
        logger.info(f"Prepared {len(final_features)} samples with {len(final_features.columns)} meta-features")
        logger.info(f"Target distribution: {final_targets.value_counts().to_dict()}")
        
        return final_features, final_targets
    
    def _train_meta_classifier(self, meta_features: pd.DataFrame, targets: pd.Series) -> Any:
        """
        Train meta-classifier.
        
        Args:
            meta_features: Meta-features
            targets: Training targets
        
        Returns:
            Trained meta-classifier
        """
        logger.info(f"Training {self.meta_classifier_type} meta-classifier...")
        
        # Create meta-classifier
        meta_classifier = self._create_meta_classifier()
        
        # Perform cross-validation
        cv_scores = cross_val_score(
            meta_classifier, meta_features, targets, 
            cv=self.cross_validation_folds, scoring='accuracy'
        )
        
        logger.info(f"Cross-validation accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        # Train on full dataset
        meta_classifier.fit(meta_features, targets)
        
        # Validate model
        validation_results = self.model_validator.validate_classification_model(
            meta_classifier, meta_features, targets
        )
        
        logger.info(f"Validation accuracy: {validation_results['accuracy']:.4f} ± {validation_results['accuracy_std']:.4f}")
        logger.info(f"Validation F1-score: {validation_results['f1_score']:.4f} ± {validation_results['f1_score_std']:.4f}")
        
        # Save model
        model_id = self.model_manager.save_model(
            model=meta_classifier,
            model_name=f"ensemble_meta_{datetime.now().strftime('%Y%m%d')}",
            model_type="ensemble",
            performance_metrics=validation_results,
            feature_names=self.meta_feature_names,
            hyperparameters={
                'meta_classifier_type': self.meta_classifier_type,
                'base_models': self.base_models,
                'use_base_features': self.use_base_features,
                'meta_feature_engineering': self.meta_feature_engineering,
                **self.meta_classifier_params
            },
            additional_info={
                'train_window': self.train_window,
                'training_samples': len(meta_features),
                'meta_feature_count': len(meta_features.columns),
                'cv_scores': cv_scores.tolist()
            }
        )
        
        # Store training history
        self.training_history.append({
            'timestamp': datetime.now(),
            'model_id': model_id,
            'samples': len(meta_features),
            'features': len(meta_features.columns),
            'accuracy': validation_results['accuracy'],
            'f1_score': validation_results['f1_score'],
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        })
        
        logger.info(f"Meta-classifier trained and saved with ID: {model_id}")
        return meta_classifier
    
    def _should_retrain(self, current_date: datetime) -> bool:
        """Check if model should be retrained."""
        if self.meta_classifier is None or self.last_training_date is None:
            return True
        
        days_since_training = (current_date - self.last_training_date).days
        return days_since_training >= self.retrain_frequency
    
    def _load_best_meta_classifier(self) -> Optional[Any]:
        """Load the best available meta-classifier."""
        best_model_id = self.model_manager.get_best_model('ensemble', 'accuracy')
        
        if best_model_id:
            model, metadata = self.model_manager.load_model(best_model_id)
            self.meta_feature_names = metadata.get('feature_names', [])
            logger.info(f"Loaded best meta-classifier: {best_model_id}")
            return model
        
        return None
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals using ensemble meta-classifier.
        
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
                meta_features, targets = self._prepare_training_data(train_df)
                
                # Train meta-classifier
                self.meta_classifier = self._train_meta_classifier(meta_features, targets)
                self.last_training_date = current_date
                
            except Exception as e:
                logger.error(f"Error training meta-classifier: {e}")
                # Try to load existing model
                self.meta_classifier = self._load_best_meta_classifier()
                if self.meta_classifier is None:
                    logger.error("No meta-classifier available for prediction")
                    return pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Load meta-classifier if not available
        if self.meta_classifier is None:
            self.meta_classifier = self._load_best_meta_classifier()
            if self.meta_classifier is None:
                logger.error("No meta-classifier available for prediction")
                return pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Generate predictions
        try:
            # Get base model predictions for entire dataset
            base_predictions = self._get_base_model_predictions(df)
            
            # Engineer meta-features
            original_features = None
            if self.use_base_features or self.meta_feature_engineering:
                features_df, _ = self.feature_engineer.engineer_features(df, create_targets=False)
                original_features = features_df
            
            if self.meta_feature_engineering:
                meta_features = self._engineer_meta_features(base_predictions, original_features)
            else:
                meta_features = base_predictions
                if self.use_base_features and original_features is not None:
                    meta_features = pd.concat([meta_features, original_features], axis=1)
            
            # Make predictions
            signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
            
            # Only predict where we have valid features
            valid_mask = ~meta_features.isna().any(axis=1)
            
            if valid_mask.sum() > 0:
                # Predict probabilities
                probabilities = self.meta_classifier.predict_proba(meta_features[valid_mask])
                predictions = self.meta_classifier.predict(meta_features[valid_mask])
                
                # Apply confidence threshold
                for i, (idx, pred, probs) in enumerate(zip(
                    meta_features[valid_mask].index, predictions, probabilities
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
                logger.warning("No valid meta-features for prediction")
        
        except Exception as e:
            logger.error(f"Error generating predictions: {e}")
            signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Store signals and calculate positions
        self.signals = signals
        self.positions = self.calculate_positions(signals)
        
        return signals
    
    def get_model_stats(self) -> Dict:
        """Get model-specific statistics."""
        base_stats = self.get_strategy_stats()
        
        model_stats = {
            'model_type': 'Ensemble Meta-Classifier',
            'meta_classifier_type': self.meta_classifier_type,
            'base_models': self.base_models,
            'use_base_features': self.use_base_features,
            'meta_feature_engineering': self.meta_feature_engineering,
            'train_window': self.train_window,
            'retrain_frequency': self.retrain_frequency,
            'confidence_threshold': self.confidence_threshold,
            'last_training_date': self.last_training_date,
            'training_history_count': len(self.training_history),
            'meta_feature_count': len(self.meta_feature_names)
        }
        
        # Add latest training metrics
        if self.training_history:
            latest_training = self.training_history[-1]
            model_stats['latest_training'] = {
                'accuracy': latest_training['accuracy'],
                'f1_score': latest_training['f1_score'],
                'cv_mean': latest_training['cv_mean'],
                'cv_std': latest_training['cv_std'],
                'samples': latest_training['samples']
            }
        
        # Add base model performance
        base_model_stats = {}
        for model_name, model_instance in self.base_model_instances.items():
            try:
                base_model_stats[model_name] = model_instance.get_strategy_stats()
            except Exception as e:
                logger.warning(f"Could not get stats from {model_name}: {e}")
        
        if base_model_stats:
            model_stats['base_model_stats'] = base_model_stats
        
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
        if self.meta_classifier is None:
            self.meta_classifier = self._load_best_meta_classifier()
            if self.meta_classifier is None:
                return {
                    'signal': Signal.HOLD.value,
                    'confidence': 0.0,
                    'probabilities': None,
                    'error': 'No meta-classifier available'
                }
        
        try:
            # Get base model predictions
            base_predictions = self._get_base_model_predictions(df)
            
            # Engineer meta-features
            original_features = None
            if self.use_base_features or self.meta_feature_engineering:
                features_df, _ = self.feature_engineer.engineer_features(df, create_targets=False)
                original_features = features_df
            
            if self.meta_feature_engineering:
                meta_features = self._engineer_meta_features(base_predictions, original_features)
            else:
                meta_features = base_predictions
                if self.use_base_features and original_features is not None:
                    meta_features = pd.concat([meta_features, original_features], axis=1)
            
            # Get the last valid row
            last_valid_idx = meta_features.dropna().index[-1]
            last_features = meta_features.loc[last_valid_idx:last_valid_idx]
            
            # Make prediction
            probabilities = self.meta_classifier.predict_proba(last_features)[0]
            prediction = self.meta_classifier.predict(last_features)[0]
            confidence = np.max(probabilities)
            
            # Map prediction to signal
            signal = Signal.HOLD.value
            if confidence >= self.confidence_threshold:
                if prediction == 1:
                    signal = Signal.BUY.value
                elif prediction == -1:
                    signal = Signal.SELL.value
            
            # Get base model predictions for context
            base_model_preds = {}
            for model_name, model_instance in self.base_model_instances.items():
                try:
                    pred = model_instance.predict_next_day(df)
                    base_model_preds[model_name] = pred
                except Exception as e:
                    logger.warning(f"Could not get prediction from {model_name}: {e}")
            
            return {
                'signal': signal,
                'confidence': float(confidence),
                'probabilities': {
                    'sell': float(probabilities[0]),  # -1 class
                    'hold': float(probabilities[1]),   # 0 class
                    'buy': float(probabilities[2])     # 1 class
                },
                'raw_prediction': int(prediction),
                'timestamp': last_valid_idx,
                'base_model_predictions': base_model_preds
            }
            
        except Exception as e:
            logger.error(f"Error in next day prediction: {e}")
            return {
                'signal': Signal.HOLD.value,
                'confidence': 0.0,
                'probabilities': None,
                'error': str(e)
            }