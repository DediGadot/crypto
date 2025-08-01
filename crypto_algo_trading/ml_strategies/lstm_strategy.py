"""
LSTM Neural Network Strategy for Crypto Trading

This strategy uses Long Short-Term Memory (LSTM) neural networks to capture
temporal patterns in cryptocurrency price movements and make daily buy/sell/hold decisions.
LSTM is particularly good at learning long-term dependencies in time series data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime, timedelta

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.utils import to_categorical
    from sklearn.model_selection import train_test_split
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    tf = None

from sklearn.metrics import classification_report, accuracy_score

from ..strategies import BaseStrategy, Signal
from ..ml_features import FeatureEngineer
from ..ml_models import ModelManager, ModelValidator

logger = logging.getLogger(__name__)


class LSTMStrategy(BaseStrategy):
    """
    LSTM Neural Network-based trading strategy.
    
    Uses LSTM networks to learn temporal patterns in price data and predict
    future price movements for generating buy/sell/hold signals.
    """
    
    def __init__(self,
                 sequence_length: int = 30,
                 lstm_units: List[int] = [50, 30],
                 dropout_rate: float = 0.2,
                 dense_units: List[int] = [20],
                 learning_rate: float = 0.001,
                 batch_size: int = 32,
                 epochs: int = 100,
                 validation_split: float = 0.2,
                 early_stopping_patience: int = 10,
                 train_window: int = 1000,
                 retrain_frequency: int = 30,
                 confidence_threshold: float = 0.6,
                 models_dir: str = "models/lstm"):
        """
        Initialize LSTM Strategy.
        
        Args:
            sequence_length: Length of input sequences
            lstm_units: List of LSTM layer units
            dropout_rate: Dropout rate for regularization
            dense_units: List of dense layer units
            learning_rate: Learning rate for optimizer
            batch_size: Training batch size
            epochs: Maximum training epochs
            validation_split: Validation data split ratio
            early_stopping_patience: Early stopping patience
            train_window: Number of historical periods for training
            retrain_frequency: Frequency of model retraining (in days)
            confidence_threshold: Minimum confidence for signal generation
            models_dir: Directory to save models
        """
        super().__init__("LSTM Neural Network Strategy")
        
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow not available. Install with: pip install tensorflow")
        
        # Model parameters
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.dense_units = dense_units
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.validation_split = validation_split
        self.early_stopping_patience = early_stopping_patience
        
        # Strategy parameters
        self.train_window = train_window
        self.retrain_frequency = retrain_frequency
        self.confidence_threshold = confidence_threshold
        
        # Initialize components
        self.feature_engineer = FeatureEngineer(
            lookback_periods=[5, 10, 20],
            target_periods=[1],  # Next day prediction
            scale_features=True,
            scaler_type='minmax'  # MinMax scaling works better for neural networks
        )
        
        self.model_manager = ModelManager(models_dir)
        
        # Model state
        self.model = None
        self.last_training_date = None
        self.feature_names = []
        self.training_history = []
        self.n_features = None
        
        logger.info(f"Initialized {self.name} with sequence length {sequence_length}")
    
    def _create_model(self, input_shape: Tuple[int, int], n_classes: int = 3) -> tf.keras.Model:
        """
        Create LSTM model architecture.
        
        Args:
            input_shape: Shape of input sequences (sequence_length, n_features)
            n_classes: Number of output classes
        
        Returns:
            Compiled Keras model
        """
        model = Sequential()
        
        # Add LSTM layers
        for i, units in enumerate(self.lstm_units):
            return_sequences = i < len(self.lstm_units) - 1  # Return sequences except for last layer
            
            if i == 0:
                # First LSTM layer with input shape
                model.add(LSTM(
                    units=units,
                    return_sequences=return_sequences,
                    input_shape=input_shape,
                    name=f'lstm_{i+1}'
                ))
            else:
                # Subsequent LSTM layers
                model.add(LSTM(
                    units=units,
                    return_sequences=return_sequences,
                    name=f'lstm_{i+1}'
                ))
            
            # Add dropout and batch normalization
            model.add(Dropout(self.dropout_rate, name=f'dropout_lstm_{i+1}'))
            model.add(BatchNormalization(name=f'bn_lstm_{i+1}'))
        
        # Add dense layers
        for i, units in enumerate(self.dense_units):
            model.add(Dense(units, activation='relu', name=f'dense_{i+1}'))
            model.add(Dropout(self.dropout_rate, name=f'dropout_dense_{i+1}'))
            model.add(BatchNormalization(name=f'bn_dense_{i+1}'))
        
        # Output layer
        model.add(Dense(n_classes, activation='softmax', name='output'))
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _prepare_training_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data with sequences and targets.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            Tuple of (X_sequences, y_sequences)
        """
        logger.info("Preparing LSTM training data...")
        
        # Engineer features
        features_df, targets_df = self.feature_engineer.engineer_features(
            df, create_targets=True, target_type='classification'
        )
        
        # Use 1-day ahead target
        target_col = 'target_1d'
        if target_col not in targets_df.columns:
            raise ValueError(f"Target column {target_col} not found")
        
        # Prepare sequences
        X_sequences, y_sequences = self.feature_engineer.prepare_sequences(
            features_df, targets_df[[target_col]], self.sequence_length
        )
        
        if len(X_sequences) < 100:
            raise ValueError(f"Insufficient training sequences: {len(X_sequences)}")
        
        # Convert targets to categorical (one-hot encoding)
        # Map: -1 (sell) -> 0, 0 (hold) -> 1, 1 (buy) -> 2
        y_mapped = y_sequences[:, 0] + 1  # Convert to 0, 1, 2
        y_categorical = to_categorical(y_mapped, num_classes=3)
        
        # Store feature information
        self.feature_names = features_df.columns.tolist()
        self.n_features = X_sequences.shape[2]
        
        logger.info(f"Prepared {len(X_sequences)} sequences with shape {X_sequences.shape}")
        logger.info(f"Target distribution: {np.bincount(y_mapped.astype(int))}")
        
        return X_sequences, y_categorical
    
    def _train_model(self, X_sequences: np.ndarray, y_sequences: np.ndarray) -> tf.keras.Model:
        """
        Train LSTM model.
        
        Args:
            X_sequences: Training sequences
            y_sequences: Training targets (categorical)
        
        Returns:
            Trained model
        """
        logger.info("Training LSTM model...")
        
        # Create model
        input_shape = (X_sequences.shape[1], X_sequences.shape[2])
        model = self._create_model(input_shape, n_classes=3)
        
        logger.info(f"Model architecture:")
        model.summary(print_fn=logger.info)
        
        # Prepare callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=self.early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        history = model.fit(
            X_sequences, y_sequences,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_split=self.validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        # Get final metrics
        final_metrics = {
            'train_loss': float(history.history['loss'][-1]),
            'train_accuracy': float(history.history['accuracy'][-1]),
            'val_loss': float(history.history['val_loss'][-1]),
            'val_accuracy': float(history.history['val_accuracy'][-1]),
            'epochs_trained': len(history.history['loss'])
        }
        
        logger.info(f"Training completed. Final validation accuracy: {final_metrics['val_accuracy']:.4f}")
        
        # Save model
        model_id = self.model_manager.save_model(
            model=model,
            model_name=f"lstm_{datetime.now().strftime('%Y%m%d')}",
            model_type="lstm",
            performance_metrics=final_metrics,
            feature_names=self.feature_names,
            hyperparameters={
                'sequence_length': self.sequence_length,
                'lstm_units': self.lstm_units,
                'dropout_rate': self.dropout_rate,
                'dense_units': self.dense_units,
                'learning_rate': self.learning_rate,
                'batch_size': self.batch_size
            },
            additional_info={
                'train_window': self.train_window,
                'training_sequences': len(X_sequences),
                'feature_count': self.n_features,
                'input_shape': input_shape
            }
        )
        
        # Store training history
        self.training_history.append({
            'timestamp': datetime.now(),
            'model_id': model_id,
            'sequences': len(X_sequences),
            'features': self.n_features,
            'val_accuracy': final_metrics['val_accuracy'],
            'epochs_trained': final_metrics['epochs_trained']
        })
        
        logger.info(f"Model trained and saved with ID: {model_id}")
        return model
    
    def _should_retrain(self, current_date: datetime) -> bool:
        """Check if model should be retrained."""
        if self.model is None or self.last_training_date is None:
            return True
        
        days_since_training = (current_date - self.last_training_date).days
        return days_since_training >= self.retrain_frequency
    
    def _load_best_model(self) -> Optional[tf.keras.Model]:
        """Load the best available model."""
        best_model_id = self.model_manager.get_best_model('lstm', 'val_accuracy')
        
        if best_model_id:
            model, metadata = self.model_manager.load_model(best_model_id)
            self.feature_names = metadata.get('feature_names', [])
            self.n_features = metadata.get('additional_info', {}).get('feature_count', 0)
            logger.info(f"Loaded best model: {best_model_id}")
            return model
        
        return None
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals using LSTM model.
        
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
                X_sequences, y_sequences = self._prepare_training_data(train_df)
                
                # Train model
                self.model = self._train_model(X_sequences, y_sequences)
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
            
            # Create sequences for prediction
            X_sequences, _ = self.feature_engineer.prepare_sequences(
                features_df, None, self.sequence_length
            )
            
            # Make predictions
            signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
            
            if len(X_sequences) > 0:
                # Predict probabilities
                probabilities = self.model.predict(X_sequences, verbose=0)
                predictions = np.argmax(probabilities, axis=1)
                
                # Map sequences back to original indices
                # Sequences start from sequence_length index
                sequence_indices = df.index[self.sequence_length:self.sequence_length + len(X_sequences)]
                
                # Apply confidence threshold and map predictions
                for i, (idx, pred, probs) in enumerate(zip(sequence_indices, predictions, probabilities)):
                    max_prob = np.max(probs)
                    
                    if max_prob >= self.confidence_threshold:
                        # Map back from positive integers to signals
                        # 0 -> -1 (sell), 1 -> 0 (hold), 2 -> 1 (buy)
                        signal_map = {0: Signal.SELL.value, 1: Signal.HOLD.value, 2: Signal.BUY.value}
                        signals[idx] = signal_map.get(pred, Signal.HOLD.value)
                
                logger.info(f"Generated {(signals == Signal.BUY.value).sum()} buy signals and "
                           f"{(signals == Signal.SELL.value).sum()} sell signals")
            else:
                logger.warning("No valid sequences for prediction")
        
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
            'model_type': 'LSTM Neural Network',
            'sequence_length': self.sequence_length,
            'lstm_units': self.lstm_units,
            'dropout_rate': self.dropout_rate,
            'dense_units': self.dense_units,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'train_window': self.train_window,
            'retrain_frequency': self.retrain_frequency,
            'confidence_threshold': self.confidence_threshold,
            'last_training_date': self.last_training_date,
            'training_history_count': len(self.training_history),
            'feature_count': self.n_features
        }
        
        # Add latest training metrics
        if self.training_history:
            latest_training = self.training_history[-1]
            model_stats['latest_training'] = {
                'val_accuracy': latest_training['val_accuracy'],
                'epochs_trained': latest_training['epochs_trained'],
                'sequences': latest_training['sequences']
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
            # Engineer features for the data
            features_df, _ = self.feature_engineer.engineer_features(df, create_targets=False)
            
            # Create sequences
            X_sequences, _ = self.feature_engineer.prepare_sequences(
                features_df, None, self.sequence_length
            )
            
            if len(X_sequences) == 0:
                return {
                    'signal': Signal.HOLD.value,
                    'confidence': 0.0,
                    'probabilities': None,
                    'error': 'Insufficient data for sequence creation'
                }
            
            # Use the last sequence for prediction
            last_sequence = X_sequences[-1:] 
            
            # Make prediction
            probabilities = self.model.predict(last_sequence, verbose=0)[0]
            prediction = np.argmax(probabilities)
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
                'timestamp': df.index[-1]
            }
            
        except Exception as e:
            logger.error(f"Error in next day prediction: {e}")
            return {
                'signal': Signal.HOLD.value,
                'confidence': 0.0,
                'probabilities': None,
                'error': str(e)
            }
    
    def save_model_checkpoint(self, filepath: str):
        """Save model checkpoint."""
        if self.model is not None:
            self.model.save(filepath)
            logger.info(f"Model checkpoint saved to {filepath}")
    
    def load_model_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        self.model = tf.keras.models.load_model(filepath)
        logger.info(f"Model checkpoint loaded from {filepath}")