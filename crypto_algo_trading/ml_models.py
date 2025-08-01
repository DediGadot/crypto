"""
Model Management Utilities for ML-based Crypto Trading

This module provides utilities for managing machine learning models including:
- Model saving and loading
- Model versioning
- Performance tracking
- Model validation
- Time series cross-validation
"""

import os
import json
import pickle
import joblib
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Manages machine learning models for crypto trading.
    
    Handles model persistence, versioning, and performance tracking.
    """
    
    def __init__(self, models_dir: str = "models"):
        """
        Initialize model manager.
        
        Args:
            models_dir: Directory to store models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        (self.models_dir / "random_forest").mkdir(exist_ok=True)
        (self.models_dir / "gradient_boosting").mkdir(exist_ok=True)
        (self.models_dir / "lstm").mkdir(exist_ok=True)
        (self.models_dir / "dqn").mkdir(exist_ok=True)
        (self.models_dir / "ensemble").mkdir(exist_ok=True)
        
        self.metadata_file = self.models_dir / "model_metadata.json"
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        """Load model metadata from file."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_metadata(self):
        """Save model metadata to file."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)
    
    def save_model(self, model: Any, model_name: str, model_type: str, 
                   performance_metrics: Dict, feature_names: List[str] = None,
                   hyperparameters: Dict = None, additional_info: Dict = None) -> str:
        """
        Save a trained model with metadata.
        
        Args:
            model: Trained model object
            model_name: Name/identifier for the model
            model_type: Type of model (e.g., 'random_forest', 'xgboost')
            performance_metrics: Dictionary of performance metrics
            feature_names: List of feature names used in training
            hyperparameters: Model hyperparameters
            additional_info: Additional information to store
        
        Returns:
            Model ID string
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_id = f"{model_name}_{timestamp}"
        
        # Create model directory
        model_dir = self.models_dir / model_type / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = model_dir / "model.pkl"
        
        try:
            # Try joblib first (better for sklearn models)
            joblib.dump(model, model_path)
        except Exception:
            # Fallback to pickle
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        
        # Save metadata
        metadata = {
            'model_id': model_id,
            'model_name': model_name,
            'model_type': model_type,
            'timestamp': timestamp,
            'model_path': str(model_path),
            'performance_metrics': performance_metrics,
            'feature_names': feature_names or [],
            'hyperparameters': hyperparameters or {},
            'additional_info': additional_info or {}
        }
        
        self.metadata[model_id] = metadata
        self._save_metadata()
        
        logger.info(f"Saved model {model_id} to {model_path}")
        return model_id
    
    def load_model(self, model_id: str) -> Tuple[Any, Dict]:
        """
        Load a trained model and its metadata.
        
        Args:
            model_id: Model identifier
        
        Returns:
            Tuple of (model, metadata)
        """
        if model_id not in self.metadata:
            raise ValueError(f"Model {model_id} not found")
        
        metadata = self.metadata[model_id]
        model_path = Path(metadata['model_path'])
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            # Try joblib first
            model = joblib.load(model_path)
        except Exception:
            # Fallback to pickle
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
        
        logger.info(f"Loaded model {model_id}")
        return model, metadata
    
    def list_models(self, model_type: str = None) -> List[Dict]:
        """
        List all saved models.
        
        Args:
            model_type: Filter by model type
        
        Returns:
            List of model metadata dictionaries
        """
        models = list(self.metadata.values())
        
        if model_type:
            models = [m for m in models if m['model_type'] == model_type]
        
        # Sort by timestamp (newest first)
        models.sort(key=lambda x: x['timestamp'], reverse=True)
        
        return models
    
    def get_best_model(self, model_type: str, metric: str = 'accuracy') -> Optional[str]:
        """
        Get the best model of a given type based on a metric.
        
        Args:
            model_type: Type of model
            metric: Metric to optimize (e.g., 'accuracy', 'f1_score')
        
        Returns:
            Model ID of the best model
        """
        models = self.list_models(model_type)
        
        if not models:
            return None
        
        # Find model with best metric
        best_model = None
        best_score = float('-inf')
        
        for model in models:
            metrics = model.get('performance_metrics', {})
            if metric in metrics:
                score = metrics[metric]
                if score > best_score:
                    best_score = score
                    best_model = model['model_id']
        
        return best_model
    
    def delete_model(self, model_id: str):
        """
        Delete a model and its files.
        
        Args:
            model_id: Model identifier
        """
        if model_id not in self.metadata:
            raise ValueError(f"Model {model_id} not found")
        
        metadata = self.metadata[model_id]
        model_path = Path(metadata['model_path'])
        
        # Delete model file and directory
        if model_path.exists():
            model_path.unlink()
            model_path.parent.rmdir()
        
        # Remove from metadata
        del self.metadata[model_id]
        self._save_metadata()
        
        logger.info(f"Deleted model {model_id}")


class ModelValidator:
    """
    Validates machine learning models using time series cross-validation.
    """
    
    def __init__(self, n_splits: int = 5, test_size: int = None):
        """
        Initialize model validator.
        
        Args:
            n_splits: Number of splits for time series CV
            test_size: Size of test set (None for automatic)
        """
        self.n_splits = n_splits
        self.test_size = test_size
    
    def time_series_split(self, X: pd.DataFrame, y: pd.Series) -> TimeSeriesSplit:
        """
        Create time series splits for cross-validation.
        
        Args:
            X: Features
            y: Targets
        
        Returns:
            TimeSeriesSplit object
        """
        return TimeSeriesSplit(n_splits=self.n_splits, test_size=self.test_size)
    
    def validate_classification_model(self, model: Any, X: pd.DataFrame, y: pd.Series) -> Dict:
        """
        Validate a classification model using time series CV.
        
        Args:
            model: Model to validate
            X: Features
            y: Targets
        
        Returns:
            Dictionary of validation metrics
        """
        tscv = self.time_series_split(X, y)
        
        fold_metrics = []
        all_y_true = []
        all_y_pred = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            # Split data
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Remove NaN values
            train_mask = ~(X_train.isna().any(axis=1) | y_train.isna())
            val_mask = ~(X_val.isna().any(axis=1) | y_val.isna())
            
            X_train = X_train[train_mask]
            y_train = y_train[train_mask]
            X_val = X_val[val_mask]
            y_val = y_val[val_mask]
            
            if len(X_train) == 0 or len(X_val) == 0:
                logger.warning(f"Skipping fold {fold} due to insufficient data")
                continue
            
            # Train and predict
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            
            # Calculate metrics
            fold_metric = {
                'fold': fold,
                'accuracy': accuracy_score(y_val, y_pred),
                'precision': precision_score(y_val, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_val, y_pred, average='weighted', zero_division=0),
                'f1_score': f1_score(y_val, y_pred, average='weighted', zero_division=0)
            }
            
            fold_metrics.append(fold_metric)
            all_y_true.extend(y_val.tolist())
            all_y_pred.extend(y_pred.tolist())
        
        if not fold_metrics:
            raise ValueError("No valid folds for validation")
        
        # Aggregate metrics
        metrics = {
            'accuracy': np.mean([m['accuracy'] for m in fold_metrics]),
            'accuracy_std': np.std([m['accuracy'] for m in fold_metrics]),
            'precision': np.mean([m['precision'] for m in fold_metrics]),
            'precision_std': np.std([m['precision'] for m in fold_metrics]),
            'recall': np.mean([m['recall'] for m in fold_metrics]),
            'recall_std': np.std([m['recall'] for m in fold_metrics]),
            'f1_score': np.mean([m['f1_score'] for m in fold_metrics]),
            'f1_score_std': np.std([m['f1_score'] for m in fold_metrics]),
            'n_folds': len(fold_metrics),
            'fold_metrics': fold_metrics
        }
        
        # Overall classification report
        if all_y_true and all_y_pred:
            metrics['classification_report'] = classification_report(
                all_y_true, all_y_pred, output_dict=True, zero_division=0
            )
            metrics['confusion_matrix'] = confusion_matrix(all_y_true, all_y_pred).tolist()
        
        return metrics
    
    def validate_regression_model(self, model: Any, X: pd.DataFrame, y: pd.Series) -> Dict:
        """
        Validate a regression model using time series CV.
        
        Args:
            model: Model to validate
            X: Features
            y: Targets
        
        Returns:
            Dictionary of validation metrics
        """
        tscv = self.time_series_split(X, y)
        
        fold_metrics = []
        all_y_true = []
        all_y_pred = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            # Split data
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Remove NaN values
            train_mask = ~(X_train.isna().any(axis=1) | y_train.isna())
            val_mask = ~(X_val.isna().any(axis=1) | y_val.isna())
            
            X_train = X_train[train_mask]
            y_train = y_train[train_mask]
            X_val = X_val[val_mask]
            y_val = y_val[val_mask]
            
            if len(X_train) == 0 or len(X_val) == 0:
                logger.warning(f"Skipping fold {fold} due to insufficient data")
                continue
            
            # Train and predict
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            
            # Calculate metrics
            fold_metric = {
                'fold': fold,
                'mse': mean_squared_error(y_val, y_pred),
                'mae': mean_absolute_error(y_val, y_pred),
                'r2': r2_score(y_val, y_pred)
            }
            
            fold_metrics.append(fold_metric)
            all_y_true.extend(y_val.tolist())
            all_y_pred.extend(y_pred.tolist())
        
        if not fold_metrics:
            raise ValueError("No valid folds for validation")
        
        # Aggregate metrics
        metrics = {
            'mse': np.mean([m['mse'] for m in fold_metrics]),
            'mse_std': np.std([m['mse'] for m in fold_metrics]),
            'mae': np.mean([m['mae'] for m in fold_metrics]),
            'mae_std': np.std([m['mae'] for m in fold_metrics]),
            'r2': np.mean([m['r2'] for m in fold_metrics]),
            'r2_std': np.std([m['r2'] for m in fold_metrics]),
            'rmse': np.sqrt(np.mean([m['mse'] for m in fold_metrics])),
            'n_folds': len(fold_metrics),
            'fold_metrics': fold_metrics
        }
        
        return metrics


class HyperparameterTuner:
    """
    Hyperparameter tuning for machine learning models using time series cross-validation.
    """
    
    def __init__(self, cv_folds: int = 3, scoring: str = 'accuracy', 
                 random_state: int = 42, n_jobs: int = -1):
        """
        Initialize hyperparameter tuner.
        
        Args:
            cv_folds: Number of CV folds
            scoring: Scoring metric
            random_state: Random state for reproducibility
            n_jobs: Number of parallel jobs
        """
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.random_state = random_state
        self.n_jobs = n_jobs
    
    def grid_search(self, model: Any, param_grid: Dict, X: pd.DataFrame, y: pd.Series) -> Tuple[Any, Dict]:
        """
        Perform grid search with time series cross-validation.
        
        Args:
            model: Model to tune
            param_grid: Parameter grid
            X: Features
            y: Targets
        
        Returns:
            Tuple of (best_model, search_results)
        """
        # Create time series CV
        tscv = TimeSeriesSplit(n_splits=self.cv_folds)
        
        # Remove NaN values
        mask = ~(X.isna().any(axis=1) | y.isna())
        X_clean = X[mask]
        y_clean = y[mask]
        
        if len(X_clean) == 0:
            raise ValueError("No valid data for hyperparameter tuning")
        
        # Perform grid search
        grid_search = GridSearchCV(
            model, param_grid, cv=tscv, scoring=self.scoring,
            n_jobs=self.n_jobs, verbose=1, return_train_score=True
        )
        
        grid_search.fit(X_clean, y_clean)
        
        # Extract results
        results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_model': grid_search.best_estimator_,
            'cv_results': grid_search.cv_results_,
            'n_samples': len(X_clean)
        }
        
        logger.info(f"Grid search completed. Best score: {grid_search.best_score_:.4f}")
        logger.info(f"Best parameters: {grid_search.best_params_}")
        
        return grid_search.best_estimator_, results
    
    def random_search(self, model: Any, param_distributions: Dict, X: pd.DataFrame, y: pd.Series,
                     n_iter: int = 100) -> Tuple[Any, Dict]:
        """
        Perform randomized search with time series cross-validation.
        
        Args:
            model: Model to tune
            param_distributions: Parameter distributions
            X: Features
            y: Targets
            n_iter: Number of iterations
        
        Returns:
            Tuple of (best_model, search_results)
        """
        # Create time series CV
        tscv = TimeSeriesSplit(n_splits=self.cv_folds)
        
        # Remove NaN values
        mask = ~(X.isna().any(axis=1) | y.isna())
        X_clean = X[mask]
        y_clean = y[mask]
        
        if len(X_clean) == 0:
            raise ValueError("No valid data for hyperparameter tuning")
        
        # Perform randomized search
        random_search = RandomizedSearchCV(
            model, param_distributions, n_iter=n_iter, cv=tscv, scoring=self.scoring,
            n_jobs=self.n_jobs, verbose=1, random_state=self.random_state, return_train_score=True
        )
        
        random_search.fit(X_clean, y_clean)
        
        # Extract results
        results = {
            'best_params': random_search.best_params_,
            'best_score': random_search.best_score_,
            'best_model': random_search.best_estimator_,
            'cv_results': random_search.cv_results_,
            'n_samples': len(X_clean),
            'n_iter': n_iter
        }
        
        logger.info(f"Random search completed. Best score: {random_search.best_score_:.4f}")
        logger.info(f"Best parameters: {random_search.best_params_}")
        
        return random_search.best_estimator_, results


class PerformanceTracker:
    """
    Tracks and analyzes model performance over time.
    """
    
    def __init__(self, tracking_file: str = "performance_tracking.json"):
        """
        Initialize performance tracker.
        
        Args:
            tracking_file: File to store performance data
        """
        self.tracking_file = Path(tracking_file)
        self.performance_data = self._load_performance_data()
    
    def _load_performance_data(self) -> Dict:
        """Load performance data from file."""
        if self.tracking_file.exists():
            with open(self.tracking_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_performance_data(self):
        """Save performance data to file."""
        with open(self.tracking_file, 'w') as f:
            json.dump(self.performance_data, f, indent=2, default=str)
    
    def record_performance(self, model_id: str, performance_metrics: Dict, 
                          timestamp: str = None):
        """
        Record performance metrics for a model.
        
        Args:
            model_id: Model identifier
            performance_metrics: Performance metrics dictionary
            timestamp: Timestamp (defaults to current time)
        """
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        
        if model_id not in self.performance_data:
            self.performance_data[model_id] = []
        
        self.performance_data[model_id].append({
            'timestamp': timestamp,
            'metrics': performance_metrics
        })
        
        self._save_performance_data()
        logger.info(f"Recorded performance for model {model_id}")
    
    def get_performance_history(self, model_id: str) -> List[Dict]:
        """
        Get performance history for a model.
        
        Args:
            model_id: Model identifier
        
        Returns:
            List of performance records
        """
        return self.performance_data.get(model_id, [])
    
    def get_latest_performance(self, model_id: str) -> Optional[Dict]:
        """
        Get latest performance metrics for a model.
        
        Args:
            model_id: Model identifier
        
        Returns:
            Latest performance record or None
        """
        history = self.get_performance_history(model_id)
        return history[-1] if history else None
    
    def compare_models(self, model_ids: List[str], metric: str = 'accuracy') -> pd.DataFrame:
        """
        Compare performance of multiple models.
        
        Args:
            model_ids: List of model identifiers
            metric: Metric to compare
        
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for model_id in model_ids:
            latest = self.get_latest_performance(model_id)
            if latest and metric in latest['metrics']:
                comparison_data.append({
                    'model_id': model_id,
                    'timestamp': latest['timestamp'],
                    metric: latest['metrics'][metric]
                })
        
        return pd.DataFrame(comparison_data).sort_values(metric, ascending=False)