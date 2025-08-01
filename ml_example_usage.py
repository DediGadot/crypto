"""
ML Trading Strategies Example Usage

This script demonstrates how to use the advanced ML algorithms for cryptocurrency trading.
It shows model training, prediction, hyperparameter tuning, and performance evaluation.
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import the ML strategies
from crypto_algo_trading.ml_strategies.random_forest_strategy import RandomForestStrategy
from crypto_algo_trading.ml_strategies.gradient_boosting_strategy import GradientBoostingStrategy
from crypto_algo_trading.ml_strategies.lstm_strategy import LSTMStrategy
from crypto_algo_trading.ml_strategies.dqn_strategy import DQNStrategy
from crypto_algo_trading.ml_strategies.ensemble_meta_strategy import EnsembleMetaStrategy

# Import supporting modules
from crypto_algo_trading.ml_features import FeatureEngineer
from crypto_algo_trading.ml_models import ModelManager, PerformanceTracker
from crypto_algo_trading.ml_hyperparameter_tuning import OptunaTuner, TradingSpecificTuner
from crypto_algo_trading.backtesting import Backtester
from crypto_algo_trading.performance import PerformanceAnalyzer
from crypto_algo_trading.data_loader import CryptoDataLoader

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def generate_sample_data(symbol="BTCUSDT", days=365):
    """
    Generate realistic sample cryptocurrency data for demonstration.
    
    Args:
        symbol: Cryptocurrency symbol
        days: Number of days of data
    
    Returns:
        DataFrame with OHLCV data
    """
    logger.info(f"Generating {days} days of sample data for {symbol}")
    
    dates = pd.date_range(start=datetime.now() - timedelta(days=days), 
                         periods=days, freq='D')
    np.random.seed(42)  # For reproducible results
    
    # Generate realistic crypto price data with trends and volatility
    base_price = 45000  # Starting price similar to Bitcoin
    
    # Create multiple trend periods
    trend_changes = np.random.choice(range(days), size=max(1, days // 100), replace=False)
    trend_changes = np.sort(np.append(trend_changes, [0, days-1]))
    
    prices = []
    current_price = base_price
    
    for i in range(days):
        # Determine current trend
        trend_idx = np.searchsorted(trend_changes, i, side='right') - 1
        if trend_idx < len(trend_changes) - 1:
            # Random trend between trend change points
            trend_strength = np.random.normal(0, 0.0015)
        else:
            trend_strength = 0
        
        # Daily return with trend and volatility
        daily_return = trend_strength + np.random.normal(0, 0.035)
        current_price *= (1 + daily_return)
        current_price = max(current_price, 1000)  # Price floor
        prices.append(current_price)
    
    prices = np.array(prices)
    
    # Create OHLCV data with realistic intraday movements
    df = pd.DataFrame({
        'open': prices * np.random.uniform(0.997, 1.003, days),
        'high': prices * np.random.uniform(1.003, 1.015, days),
        'low': prices * np.random.uniform(0.985, 0.997, days),
        'close': prices,
        'volume': np.random.lognormal(16, 0.8, days)
    }, index=dates)
    
    # Ensure OHLC relationships are valid
    df['high'] = np.maximum(df['high'], np.maximum(df['open'], df['close']))
    df['low'] = np.minimum(df['low'], np.minimum(df['open'], df['close']))
    
    logger.info(f"Generated data: {len(df)} days, price range ${df['close'].min():.0f} - ${df['close'].max():.0f}")
    
    return df


def demonstrate_feature_engineering(data):
    """Demonstrate feature engineering capabilities."""
    logger.info("=== Feature Engineering Demonstration ===")
    
    # Initialize feature engineer
    feature_engineer = FeatureEngineer(
        lookback_periods=[5, 10, 20, 50],
        target_periods=[1, 3, 7],
        scale_features=True,
        scaler_type='standard'
    )
    
    # Engineer features
    features_df, targets_df = feature_engineer.engineer_features(
        data, create_targets=True, target_type='classification'
    )
    
    logger.info(f"Created {len(features_df.columns)} features from OHLCV data")
    logger.info(f"Feature types include:")
    
    # Categorize features
    feature_categories = {
        'Price Features': [col for col in features_df.columns if 'price' in col.lower()],
        'Technical Indicators': [col for col in features_df.columns if any(indicator in col for indicator in ['sma_', 'ema_', 'rsi_', 'macd', 'bb_'])],
        'Volume Features': [col for col in features_df.columns if 'volume' in col.lower()],
        'Statistical Features': [col for col in features_df.columns if any(stat in col for stat in ['mean_', 'std_', 'skew_', 'kurt_'])],
        'Momentum Features': [col for col in features_df.columns if 'momentum' in col.lower()],
        'Pattern Features': [col for col in features_df.columns if any(pattern in col for pattern in ['bullish', 'bearish', 'doji', 'hammer'])],
        'Time Features': [col for col in features_df.columns if any(time_feat in col for time_feat in ['hour', 'day', 'month', 'session'])]
    }
    
    for category, features in feature_categories.items():
        if features:
            logger.info(f"  - {category}: {len(features)} features")
    
    # Show target distribution
    target_col = 'target_1d'
    if target_col in targets_df.columns:
        target_dist = targets_df[target_col].value_counts().sort_index()
        logger.info(f"Target distribution ({target_col}): {target_dist.to_dict()}")
    
    return feature_engineer, features_df, targets_df


def demonstrate_random_forest_strategy(data):
    """Demonstrate Random Forest strategy."""
    logger.info("=== Random Forest Strategy Demonstration ===")
    
    # Initialize strategy
    rf_strategy = RandomForestStrategy(
        n_estimators=100,
        max_depth=15,
        train_window=300,
        retrain_frequency=90,
        confidence_threshold=0.6,
        use_hyperparameter_tuning=False,  # Set to True for better performance
        models_dir="models/demo_rf"
    )
    
    # Generate signals
    logger.info("Training Random Forest model and generating signals...")
    signals = rf_strategy.generate_signals(data)
    
    # Analyze results
    signal_counts = signals.value_counts()
    logger.info(f"Signal distribution: {signal_counts.to_dict()}")
    
    # Get feature importance
    importance = rf_strategy.get_feature_importance()
    if importance is not None:
        logger.info("Top 10 most important features:")
        for idx, row in importance.head(10).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
    
    # Get model statistics
    stats = rf_strategy.get_model_stats()
    logger.info(f"Model accuracy: {stats.get('latest_training', {}).get('accuracy', 'N/A')}")
    logger.info(f"Model F1-score: {stats.get('latest_training', {}).get('f1_score', 'N/A')}")
    
    # Demonstrate next-day prediction
    prediction = rf_strategy.predict_next_day(data)
    logger.info(f"Next day prediction: {prediction}")
    
    return rf_strategy, signals


def demonstrate_gradient_boosting_strategy(data):
    """Demonstrate Gradient Boosting strategy."""
    logger.info("=== Gradient Boosting Strategy Demonstration ===")
    
    try:
        # Initialize strategy
        gb_strategy = GradientBoostingStrategy(
            boosting_algorithm='xgboost',
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            train_window=300,
            retrain_frequency=90,
            confidence_threshold=0.6,
            use_hyperparameter_tuning=False,
            models_dir="models/demo_gb"
        )
        
        # Generate signals
        logger.info("Training XGBoost model and generating signals...")
        signals = gb_strategy.generate_signals(data)
        
        # Analyze results
        signal_counts = signals.value_counts()
        logger.info(f"Signal distribution: {signal_counts.to_dict()}")
        
        # Get feature importance
        importance = gb_strategy.get_feature_importance()
        if importance is not None:
            logger.info("Top 10 most important features:")
            for idx, row in importance.head(10).iterrows():
                logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        # Get model statistics
        stats = gb_strategy.get_model_stats()
        logger.info(f"Model accuracy: {stats.get('latest_training', {}).get('accuracy', 'N/A')}")
        
        # Demonstrate next-day prediction
        prediction = gb_strategy.predict_next_day(data)
        logger.info(f"Next day prediction: {prediction}")
        
        return gb_strategy, signals
        
    except ImportError:
        logger.warning("XGBoost not available, skipping Gradient Boosting demonstration")
        return None, None


def demonstrate_lstm_strategy(data):
    """Demonstrate LSTM strategy."""
    logger.info("=== LSTM Neural Network Strategy Demonstration ===")
    
    try:
        # Initialize strategy with smaller parameters for faster training
        lstm_strategy = LSTMStrategy(
            sequence_length=20,
            lstm_units=[30, 20],
            dropout_rate=0.2,
            dense_units=[15],
            learning_rate=0.001,
            batch_size=32,
            epochs=20,  # Reduced for demo
            train_window=300,
            retrain_frequency=90,
            confidence_threshold=0.6,
            models_dir="models/demo_lstm"
        )
        
        # Generate signals
        logger.info("Training LSTM model and generating signals...")
        logger.info("Note: LSTM training may take a few minutes...")
        signals = lstm_strategy.generate_signals(data)
        
        # Analyze results
        signal_counts = signals.value_counts()
        logger.info(f"Signal distribution: {signal_counts.to_dict()}")
        
        # Get model statistics
        stats = lstm_strategy.get_model_stats()
        logger.info(f"Model validation accuracy: {stats.get('latest_training', {}).get('val_accuracy', 'N/A')}")
        logger.info(f"Training epochs: {stats.get('latest_training', {}).get('epochs_trained', 'N/A')}")
        
        # Demonstrate next-day prediction
        prediction = lstm_strategy.predict_next_day(data)
        logger.info(f"Next day prediction: {prediction}")
        
        return lstm_strategy, signals
        
    except ImportError:
        logger.warning("TensorFlow not available, skipping LSTM demonstration")
        return None, None


def demonstrate_ensemble_strategy(data, base_strategies):
    """Demonstrate Ensemble Meta-Classifier strategy."""
    logger.info("=== Ensemble Meta-Classifier Strategy Demonstration ===")
    
    # Filter out None strategies
    available_models = []
    for strategy in base_strategies:
        if strategy is not None:
            if hasattr(strategy, 'name'):
                if 'Random Forest' in strategy.name:
                    available_models.append('random_forest')
                elif 'Gradient Boosting' in strategy.name:
                    available_models.append('xgboost')
                elif 'LSTM' in strategy.name:
                    available_models.append('lstm')
    
    if len(available_models) < 2:
        logger.warning("Need at least 2 base models for ensemble, skipping demonstration")
        return None, None
    
    # Initialize ensemble strategy
    ensemble_strategy = EnsembleMetaStrategy(
        base_models=available_models,
        meta_classifier='random_forest',
        train_window=300,
        retrain_frequency=90,
        confidence_threshold=0.6,
        use_base_features=True,
        meta_feature_engineering=True,
        models_dir="models/demo_ensemble"
    )
    
    # Generate signals
    logger.info(f"Training ensemble with base models: {available_models}")
    signals = ensemble_strategy.generate_signals(data)
    
    # Analyze results
    signal_counts = signals.value_counts()
    logger.info(f"Signal distribution: {signal_counts.to_dict()}")
    
    # Get model statistics
    stats = ensemble_strategy.get_model_stats()
    logger.info(f"Meta-classifier accuracy: {stats.get('latest_training', {}).get('accuracy', 'N/A')}")
    logger.info(f"Cross-validation score: {stats.get('latest_training', {}).get('cv_mean', 'N/A'):.4f} ± {stats.get('latest_training', {}).get('cv_std', 'N/A'):.4f}")
    
    # Demonstrate next-day prediction
    prediction = ensemble_strategy.predict_next_day(data)
    logger.info(f"Next day prediction: {prediction}")
    
    if 'base_model_predictions' in prediction:
        logger.info("Base model predictions:")
        for model_name, pred in prediction['base_model_predictions'].items():
            logger.info(f"  {model_name}: {pred.get('signal', 'N/A')} (confidence: {pred.get('confidence', 'N/A')})")
    
    return ensemble_strategy, signals


def demonstrate_hyperparameter_tuning(data):
    """Demonstrate hyperparameter tuning with Optuna."""
    logger.info("=== Hyperparameter Tuning Demonstration ===")
    
    try:
        # Initialize Optuna tuner
        tuner = OptunaTuner(
            n_trials=20,  # Reduced for demo
            random_state=42
        )
        
        # Prepare data for tuning
        feature_engineer = FeatureEngineer(
            lookback_periods=[5, 10, 20],
            target_periods=[1],
            scale_features=True
        )
        
        features_df, targets_df = feature_engineer.engineer_features(
            data.iloc[-200:],  # Use recent data for tuning
            create_targets=True, 
            target_type='classification'
        )
        
        # Clean data
        target_col = 'target_1d'
        combined_df = pd.concat([features_df, targets_df[[target_col]]], axis=1).dropna()
        
        if len(combined_df) < 50:
            logger.warning("Insufficient data for hyperparameter tuning")
            return
        
        X = combined_df[features_df.columns]
        y = combined_df[target_col]
        
        # Fit and transform features
        feature_engineer.fit_scaler(X)
        X_scaled = feature_engineer.transform_features(X)
        
        logger.info(f"Tuning Random Forest with {len(X_scaled)} samples...")
        
        # Tune Random Forest
        best_params, best_score = tuner.tune_random_forest(X_scaled, y, scoring='accuracy')
        
        logger.info(f"Best Random Forest parameters: {best_params}")
        logger.info(f"Best cross-validation score: {best_score:.4f}")
        
        # Try XGBoost tuning if available
        try:
            logger.info("Tuning XGBoost...")
            best_params_xgb, best_score_xgb = tuner.tune_xgboost(X_scaled, y, scoring='accuracy')
            
            logger.info(f"Best XGBoost parameters: {best_params_xgb}")
            logger.info(f"Best XGBoost score: {best_score_xgb:.4f}")
            
        except ImportError:
            logger.info("XGBoost not available for hyperparameter tuning")
        
    except ImportError:
        logger.warning("Optuna not available, skipping hyperparameter tuning demonstration")


def demonstrate_backtesting_and_performance(strategies, data):
    """Demonstrate backtesting and performance analysis."""
    logger.info("=== Backtesting and Performance Analysis ===")
    
    # Initialize backtester
    backtester = Backtester(
        initial_balance=10000,
        commission=0.001,  # 0.1% commission
        slippage=0.0005   # 0.05% slippage
    )
    
    # Initialize performance analyzer
    analyzer = PerformanceAnalyzer()
    
    results = {}
    
    # Run backtests for all strategies
    for strategy in strategies:
        if strategy is not None:
            logger.info(f"Backtesting {strategy.name}...")
            
            try:
                strategy_results = backtester.run_backtest(strategy, data)
                results[strategy.name] = strategy_results
                
                # Calculate performance metrics
                portfolio_metrics = analyzer.calculate_portfolio_metrics(
                    strategy_results['portfolio_value'],
                    benchmark=data['close']
                )
                
                logger.info(f"{strategy.name} Results:")
                logger.info(f"  Total Return: {portfolio_metrics['total_return']:.2%}")
                logger.info(f"  Sharpe Ratio: {portfolio_metrics['sharpe_ratio']:.2f}")
                logger.info(f"  Max Drawdown: {portfolio_metrics['max_drawdown']:.2%}")
                logger.info(f"  Volatility: {portfolio_metrics['volatility']:.2%}")
                
                if len(strategy_results['trades']) > 0:
                    trade_metrics = analyzer.calculate_trade_metrics(strategy_results['trades'])
                    logger.info(f"  Total Trades: {trade_metrics['total_trades']}")
                    logger.info(f"  Win Rate: {trade_metrics['win_rate']:.2%}")
                    logger.info(f"  Avg Win: {trade_metrics['avg_win']:.2%}")
                    logger.info(f"  Avg Loss: {trade_metrics['avg_loss']:.2%}")
                
            except Exception as e:
                logger.error(f"Error backtesting {strategy.name}: {e}")
    
    # Compare strategies
    if len(results) > 1:
        logger.info("\n=== Strategy Comparison ===")
        comparison_data = []
        
        for name, result in results.items():
            portfolio_metrics = analyzer.calculate_portfolio_metrics(
                result['portfolio_value'],
                benchmark=data['close']
            )
            
            comparison_data.append({
                'Strategy': name,
                'Total Return': portfolio_metrics['total_return'],
                'Sharpe Ratio': portfolio_metrics['sharpe_ratio'],
                'Max Drawdown': portfolio_metrics['max_drawdown'],
                'Trades': len(result['trades'])
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Sharpe Ratio', ascending=False)
        
        logger.info("Strategy Rankings (by Sharpe Ratio):")
        for idx, row in comparison_df.iterrows():
            logger.info(f"{idx+1}. {row['Strategy']}: {row['Sharpe Ratio']:.2f}")
    
    return results


def demonstrate_model_management():
    """Demonstrate model management utilities."""
    logger.info("=== Model Management Demonstration ===")
    
    # Initialize model manager
    model_manager = ModelManager("models/demo_mgmt")
    
    # List existing models
    all_models = model_manager.list_models()
    logger.info(f"Found {len(all_models)} existing models")
    
    if all_models:
        # Show model types
        model_types = {}
        for model in all_models:
            model_type = model['model_type']
            if model_type not in model_types:
                model_types[model_type] = 0
            model_types[model_type] += 1
        
        logger.info("Model types:")
        for model_type, count in model_types.items():
            logger.info(f"  {model_type}: {count} models")
            
            # Get best model of this type
            best_model_id = model_manager.get_best_model(model_type, 'accuracy')
            if best_model_id:
                best_model_info = model_manager.metadata[best_model_id]
                accuracy = best_model_info['performance_metrics'].get('accuracy', 'N/A')
                logger.info(f"    Best {model_type} model: {best_model_id} (accuracy: {accuracy})")
    
    # Initialize performance tracker
    performance_tracker = PerformanceTracker("performance_demo.json")
    
    # Show performance history if available  
    performance_data = performance_tracker.performance_data
    if performance_data:
        logger.info(f"Performance tracking data available for {len(performance_data)} models")
        
        # Show latest performance for each model
        for model_id in list(performance_data.keys())[:5]:  # Show first 5
            latest = performance_tracker.get_latest_performance(model_id)
            if latest:
                metrics = latest['metrics']
                logger.info(f"  {model_id}: {metrics}")


def main():
    """Main demonstration function."""
    logger.info("Starting ML Trading Strategies Demonstration")
    logger.info("=" * 60)
    
    # Generate sample data
    data = generate_sample_data("BTCUSDT", days=500)
    
    # Demonstrate feature engineering
    feature_engineer, features_df, targets_df = demonstrate_feature_engineering(data)
    
    # Demonstrate individual strategies
    strategies = []
    
    # Random Forest
    rf_strategy, rf_signals = demonstrate_random_forest_strategy(data)
    if rf_strategy:
        strategies.append(rf_strategy)
    
    # Gradient Boosting
    gb_strategy, gb_signals = demonstrate_gradient_boosting_strategy(data)
    if gb_strategy:
        strategies.append(gb_strategy)
    
    # LSTM (commented out by default due to training time)
    # lstm_strategy, lstm_signals = demonstrate_lstm_strategy(data)
    # if lstm_strategy:
    #     strategies.append(lstm_strategy)
    
    # Ensemble Strategy
    ensemble_strategy, ensemble_signals = demonstrate_ensemble_strategy(data, strategies)
    if ensemble_strategy:
        strategies.append(ensemble_strategy)
    
    # Hyperparameter tuning demonstration
    demonstrate_hyperparameter_tuning(data)
    
    # Backtesting and performance analysis
    backtest_results = demonstrate_backtesting_and_performance(strategies, data)
    
    # Model management demonstration
    demonstrate_model_management()
    
    logger.info("=" * 60)
    logger.info("ML Trading Strategies Demonstration Complete!")
    logger.info("\nKey Takeaways:")
    logger.info("1. Multiple ML algorithms can be applied to crypto trading")
    logger.info("2. Feature engineering is crucial for model performance")
    logger.info("3. Ensemble methods can combine multiple models effectively")
    logger.info("4. Hyperparameter tuning can significantly improve results")
    logger.info("5. Proper backtesting and performance analysis is essential")
    logger.info("6. Model management allows for systematic model deployment")
    
    logger.info("\nNext Steps:")
    logger.info("1. Install additional dependencies (XGBoost, LightGBM, TensorFlow, Optuna)")
    logger.info("2. Use real cryptocurrency data from exchanges")
    logger.info("3. Experiment with different feature engineering approaches")
    logger.info("4. Tune hyperparameters more extensively")
    logger.info("5. Implement live trading with paper trading first")
    logger.info("6. Add more sophisticated risk management")


if __name__ == "__main__":
    # Suppress TensorFlow warnings for cleaner output
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    main()