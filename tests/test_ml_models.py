"""
Unit tests for ML model management utilities.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path
from datetime import datetime

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crypto_algo_trading.ml_models import ModelManager, ModelValidator, HyperparameterTuner, PerformanceTracker
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification


class TestModelManager:
    """Test cases for ModelManager class."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def model_manager(self, temp_dir):
        """Create ModelManager instance for testing."""
        return ModelManager(temp_dir)
    
    @pytest.fixture
    def sample_model(self):
        """Create sample trained model for testing."""
        X, y = make_classification(n_samples=100, n_features=10, random_state=42)
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)
        return model
    
    def test_init(self, temp_dir):
        """Test ModelManager initialization."""
        manager = ModelManager(temp_dir)
        
        # Check directories are created
        assert Path(temp_dir).exists()
        assert (Path(temp_dir) / "random_forest").exists()
        assert (Path(temp_dir) / "gradient_boosting").exists()
        assert (Path(temp_dir) / "lstm").exists()
        assert (Path(temp_dir) / "dqn").exists()
        assert (Path(temp_dir) / "ensemble").exists()
        
        # Check metadata file handling
        assert manager.metadata_file.exists()
        assert isinstance(manager.metadata, dict)
    
    def test_save_model(self, model_manager, sample_model):
        """Test model saving functionality."""
        performance_metrics = {'accuracy': 0.85, 'f1_score': 0.82}
        feature_names = [f'feature_{i}' for i in range(10)]
        hyperparameters = {'n_estimators': 10, 'random_state': 42}
        
        model_id = model_manager.save_model(
            model=sample_model,
            model_name="test_model",
            model_type="random_forest",
            performance_metrics=performance_metrics,
            feature_names=feature_names,
            hyperparameters=hyperparameters
        )
        
        # Check model ID format
        assert isinstance(model_id, str)
        assert model_id.startswith("test_model_")
        
        # Check metadata is stored
        assert model_id in model_manager.metadata
        metadata = model_manager.metadata[model_id]
        assert metadata['model_name'] == 'test_model'
        assert metadata['model_type'] == 'random_forest'
        assert metadata['performance_metrics'] == performance_metrics
        assert metadata['feature_names'] == feature_names
        assert metadata['hyperparameters'] == hyperparameters
        
        # Check model file exists
        model_path = Path(metadata['model_path'])
        assert model_path.exists()
    
    def test_load_model(self, model_manager, sample_model):
        """Test model loading functionality."""
        # Save a model first
        model_id = model_manager.save_model(
            model=sample_model,
            model_name="test_model",
            model_type="random_forest",
            performance_metrics={'accuracy': 0.85}
        )
        
        # Load the model
        loaded_model, metadata = model_manager.load_model(model_id)
        
        # Check model is loaded correctly
        assert isinstance(loaded_model, RandomForestClassifier)
        assert loaded_model.n_estimators == sample_model.n_estimators
        
        # Check metadata
        assert isinstance(metadata, dict)
        assert metadata['model_id'] == model_id
        assert metadata['model_name'] == 'test_model'
    
    def test_load_nonexistent_model(self, model_manager):
        """Test loading non-existent model."""
        with pytest.raises(ValueError):
            model_manager.load_model("nonexistent_model")
    
    def test_list_models(self, model_manager, sample_model):
        """Test model listing functionality."""
        # Initially no models
        models = model_manager.list_models()
        assert len(models) == 0
        
        # Save some models
        model_id1 = model_manager.save_model(
            sample_model, "model1", "random_forest", {'accuracy': 0.8}
        )
        model_id2 = model_manager.save_model(
            sample_model, "model2", "gradient_boosting", {'accuracy': 0.85}
        )
        
        # List all models
        all_models = model_manager.list_models()
        assert len(all_models) == 2
        
        # List models by type
        rf_models = model_manager.list_models(model_type="random_forest")
        assert len(rf_models) == 1
        assert rf_models[0]['model_id'] == model_id1
        
        gb_models = model_manager.list_models(model_type="gradient_boosting")
        assert len(gb_models) == 1
        assert gb_models[0]['model_id'] == model_id2
    
    def test_get_best_model(self, model_manager, sample_model):
        """Test best model selection."""
        # Save models with different performance
        model_id1 = model_manager.save_model(
            sample_model, "model1", "random_forest", {'accuracy': 0.8, 'f1_score': 0.75}
        )
        model_id2 = model_manager.save_model(
            sample_model, "model2", "random_forest", {'accuracy': 0.85, 'f1_score': 0.8}
        )
        
        # Test getting best by accuracy
        best_model_id = model_manager.get_best_model("random_forest", "accuracy")
        assert best_model_id == model_id2
        
        # Test getting best by f1_score
        best_model_id = model_manager.get_best_model("random_forest", "f1_score")
        assert best_model_id == model_id2
        
        # Test with non-existent model type
        best_model_id = model_manager.get_best_model("nonexistent", "accuracy")
        assert best_model_id is None
    
    def test_delete_model(self, model_manager, sample_model):
        """Test model deletion."""
        # Save a model
        model_id = model_manager.save_model(
            sample_model, "test_model", "random_forest", {'accuracy': 0.8}
        )
        
        # Check model exists
        assert model_id in model_manager.metadata
        model_path = Path(model_manager.metadata[model_id]['model_path'])
        assert model_path.exists()
        
        # Delete model
        model_manager.delete_model(model_id)
        
        # Check model is deleted
        assert model_id not in model_manager.metadata
        assert not model_path.exists()
        
        # Test deleting non-existent model
        with pytest.raises(ValueError):
            model_manager.delete_model("nonexistent_model")


class TestModelValidator:
    """Test cases for ModelValidator class."""
    
    @pytest.fixture
    def validator(self):
        """Create ModelValidator instance for testing."""
        return ModelValidator(n_splits=3)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        # Create time series data
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        X, y = make_classification(n_samples=100, n_features=5, n_classes=3, random_state=42)
        
        X_df = pd.DataFrame(X, index=dates, columns=[f'feature_{i}' for i in range(5)])
        y_series = pd.Series(y, index=dates, name='target')
        
        return X_df, y_series
    
    def test_init(self):
        """Test ModelValidator initialization."""
        validator = ModelValidator(n_splits=5, test_size=50)
        assert validator.n_splits == 5
        assert validator.test_size == 50
    
    def test_time_series_split(self, validator, sample_data):
        """Test time series split creation."""
        X, y = sample_data
        tscv = validator.time_series_split(X, y)
        
        # Check splits
        splits = list(tscv.split(X))
        assert len(splits) == validator.n_splits
        
        # Check that training sets are increasing and test sets are after training sets
        for i, (train_idx, test_idx) in enumerate(splits):
            assert len(train_idx) > 0
            assert len(test_idx) > 0
            assert max(train_idx) < min(test_idx)  # No data leakage
    
    def test_validate_classification_model(self, validator, sample_data):
        """Test classification model validation."""
        X, y = sample_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        
        results = validator.validate_classification_model(model, X, y)
        
        # Check required metrics are present
        required_metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'n_folds']
        for metric in required_metrics:
            assert metric in results
            assert isinstance(results[metric], (int, float))
        
        # Check standard deviations
        for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
            assert f'{metric}_std' in results
        
        # Check fold metrics
        assert 'fold_metrics' in results
        assert len(results['fold_metrics']) <= validator.n_splits
        
        # Check classification report and confusion matrix
        assert 'classification_report' in results
        assert 'confusion_matrix' in results
    
    def test_validate_regression_model(self, validator):
        """Test regression model validation."""
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.datasets import make_regression
        
        # Create regression data
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        X, y = make_regression(n_samples=100, n_features=5, random_state=42)
        
        X_df = pd.DataFrame(X, index=dates)
        y_series = pd.Series(y, index=dates)
        
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        
        results = validator.validate_regression_model(model, X_df, y_series)
        
        # Check required metrics are present
        required_metrics = ['mse', 'mae', 'r2', 'rmse', 'n_folds']
        for metric in required_metrics:
            assert metric in results
            assert isinstance(results[metric], (int, float))
        
        # Check standard deviations
        for metric in ['mse', 'mae', 'r2']:
            assert f'{metric}_std' in results
        
        # Check fold metrics
        assert 'fold_metrics' in results
        assert len(results['fold_metrics']) <= validator.n_splits


class TestHyperparameterTuner:
    """Test cases for HyperparameterTuner class."""
    
    @pytest.fixture
    def tuner(self):
        """Create HyperparameterTuner instance for testing."""
        return HyperparameterTuner(cv_folds=3, scoring='accuracy', n_jobs=1)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        X, y = make_classification(n_samples=100, n_features=5, random_state=42)
        
        X_df = pd.DataFrame(X, index=dates)
        y_series = pd.Series(y, index=dates)
        
        return X_df, y_series
    
    def test_init(self):
        """Test HyperparameterTuner initialization."""
        tuner = HyperparameterTuner(cv_folds=5, scoring='f1', random_state=123, n_jobs=2)
        assert tuner.cv_folds == 5
        assert tuner.scoring == 'f1'
        assert tuner.random_state == 123
        assert tuner.n_jobs == 2
    
    def test_grid_search(self, tuner, sample_data):
        """Test grid search hyperparameter tuning."""
        X, y = sample_data
        model = RandomForestClassifier(random_state=42)
        
        param_grid = {
            'n_estimators': [5, 10],
            'max_depth': [3, 5]
        }
        
        best_model, results = tuner.grid_search(model, param_grid, X, y)
        
        # Check results structure
        assert isinstance(best_model, RandomForestClassifier)
        assert 'best_params' in results
        assert 'best_score' in results
        assert 'cv_results' in results
        assert 'n_samples' in results
        
        # Check best parameters are from the grid
        assert results['best_params']['n_estimators'] in [5, 10]
        assert results['best_params']['max_depth'] in [3, 5]
        
        # Check score is reasonable
        assert 0 <= results['best_score'] <= 1
    
    def test_random_search(self, tuner, sample_data):
        """Test random search hyperparameter tuning."""
        from scipy.stats import randint
        
        X, y = sample_data
        model = RandomForestClassifier(random_state=42)
        
        param_distributions = {
            'n_estimators': randint(5, 20),
            'max_depth': randint(3, 10)
        }
        
        best_model, results = tuner.random_search(
            model, param_distributions, X, y, n_iter=5
        )
        
        # Check results structure
        assert isinstance(best_model, RandomForestClassifier)
        assert 'best_params' in results
        assert 'best_score' in results
        assert 'cv_results' in results
        assert 'n_samples' in results
        assert 'n_iter' in results
        assert results['n_iter'] == 5
        
        # Check score is reasonable  
        assert 0 <= results['best_score'] <= 1


class TestPerformanceTracker:
    """Test cases for PerformanceTracker class."""
    
    @pytest.fixture
    def temp_file(self):
        """Create temporary file for testing."""
        import tempfile
        fd, path = tempfile.mkstemp(suffix='.json')
        os.close(fd)
        yield path
        if os.path.exists(path):
            os.unlink(path)
    
    @pytest.fixture
    def tracker(self, temp_file):
        """Create PerformanceTracker instance for testing."""
        return PerformanceTracker(temp_file)
    
    def test_init(self, temp_file):
        """Test PerformanceTracker initialization."""
        tracker = PerformanceTracker(temp_file)
        assert tracker.tracking_file.name == os.path.basename(temp_file)
        assert isinstance(tracker.performance_data, dict)
    
    def test_record_performance(self, tracker):
        """Test performance recording."""
        model_id = "test_model_001"
        metrics = {'accuracy': 0.85, 'f1_score': 0.82}
        timestamp = datetime.now().isoformat()
        
        tracker.record_performance(model_id, metrics, timestamp)
        
        # Check data is recorded
        assert model_id in tracker.performance_data
        assert len(tracker.performance_data[model_id]) == 1
        
        record = tracker.performance_data[model_id][0]
        assert record['timestamp'] == timestamp
        assert record['metrics'] == metrics
        
        # Record another performance
        metrics2 = {'accuracy': 0.87, 'f1_score': 0.84}
        tracker.record_performance(model_id, metrics2)
        
        assert len(tracker.performance_data[model_id]) == 2
    
    def test_get_performance_history(self, tracker):
        """Test performance history retrieval."""
        model_id = "test_model_001"
        
        # Initially empty
        history = tracker.get_performance_history(model_id)
        assert history == []
        
        # Add some records
        tracker.record_performance(model_id, {'accuracy': 0.8})
        tracker.record_performance(model_id, {'accuracy': 0.85})
        
        history = tracker.get_performance_history(model_id)
        assert len(history) == 2
        assert history[0]['metrics']['accuracy'] == 0.8
        assert history[1]['metrics']['accuracy'] == 0.85
    
    def test_get_latest_performance(self, tracker):
        """Test latest performance retrieval."""
        model_id = "test_model_001"
        
        # Initially None
        latest = tracker.get_latest_performance(model_id)
        assert latest is None
        
        # Add records
        tracker.record_performance(model_id, {'accuracy': 0.8})
        tracker.record_performance(model_id, {'accuracy': 0.85})
        
        latest = tracker.get_latest_performance(model_id)
        assert latest['metrics']['accuracy'] == 0.85
    
    def test_compare_models(self, tracker):
        """Test model comparison."""
        # Add performance for multiple models
        tracker.record_performance("model_1", {'accuracy': 0.8, 'f1_score': 0.75})
        tracker.record_performance("model_2", {'accuracy': 0.85, 'f1_score': 0.82})
        tracker.record_performance("model_3", {'accuracy': 0.78, 'f1_score': 0.8})
        
        # Compare by accuracy
        comparison = tracker.compare_models(["model_1", "model_2", "model_3"], "accuracy")
        
        assert isinstance(comparison, pd.DataFrame)
        assert len(comparison) == 3
        assert 'model_id' in comparison.columns
        assert 'accuracy' in comparison.columns
        assert 'timestamp' in comparison.columns
        
        # Check sorting (highest first)
        assert comparison.iloc[0]['model_id'] == 'model_2'  # Highest accuracy
        assert comparison.iloc[0]['accuracy'] == 0.85
    
    def test_persistence(self, temp_file):
        """Test data persistence."""
        # Create tracker and add data
        tracker1 = PerformanceTracker(temp_file)
        tracker1.record_performance("model_1", {'accuracy': 0.8})
        
        # Create new tracker with same file
        tracker2 = PerformanceTracker(temp_file)
        
        # Check data is loaded
        assert "model_1" in tracker2.performance_data
        history = tracker2.get_performance_history("model_1")
        assert len(history) == 1
        assert history[0]['metrics']['accuracy'] == 0.8