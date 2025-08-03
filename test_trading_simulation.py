#!/usr/bin/env python3
"""
Quick test for trading simulation components
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

def create_mock_evaluation_results():
    """Create mock ML evaluation results for testing"""
    results = {
        "RandomForest": {
            "test_accuracy": 0.65,
            "precision": 0.63,
            "recall": 0.64,
            "f1_score": 0.635
        },
        "XGBoost": {
            "test_accuracy": 0.68,
            "precision": 0.66,
            "recall": 0.67,
            "f1_score": 0.665
        }
    }
    
    filename = f"ml_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Created mock evaluation results: {filename}")
    return filename

def create_mock_predictions():
    """Create mock predictions for testing"""
    # Generate 60 days of mock data
    dates = pd.date_range(end=datetime.now(), periods=60, freq='D')
    symbols = ['BTC', 'ETH', 'BNB', 'XRP', 'SOL']
    
    predictions = []
    for date in dates:
        for symbol in symbols:
            # Random prediction
            pred_choice = np.random.choice(['BUY', 'HOLD', 'SELL'], p=[0.3, 0.4, 0.3])
            confidence = np.random.uniform(0.5, 0.9)
            
            predictions.append({
                'date': date,
                'symbol': symbol,
                'prediction': pred_choice,
                'confidence': confidence,
                'buy_prob': np.random.uniform(0.2, 0.4),
                'hold_prob': np.random.uniform(0.3, 0.5),
                'sell_prob': np.random.uniform(0.2, 0.4),
                'close_price': np.random.uniform(100, 50000) if symbol == 'BTC' else np.random.uniform(10, 5000)
            })
    
    df = pd.DataFrame(predictions)
    df.to_csv('predictions_XGBoost.csv', index=False)
    
    print("✓ Created mock predictions: predictions_XGBoost.csv")
    return df

def create_mock_model_weights():
    """Create mock model weights directory"""
    Path('model_weights').mkdir(exist_ok=True)
    
    # Create empty model files
    for algo in ['RandomForest', 'XGBoost']:
        model_file = Path('model_weights') / f"{algo}_model.pkl"
        model_file.touch()
    
    print("✓ Created mock model weights directory")

def test_basic_simulation():
    """Test basic simulation functionality"""
    print("\n=== Testing Trading Simulation ===")
    
    # Import simulator
    from run_trading_simulation import TradingSimulator
    
    simulator = TradingSimulator('model_weights', 'historical_data')
    
    # Test loading best model
    try:
        algo, metrics = simulator.load_best_model()
        print(f"✓ Best algorithm: {algo} (accuracy: {metrics['test_accuracy']:.2%})")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return False
    
    # Test basic calculations
    mock_results = {
        'initial_capital': 1000,
        'final_value': 1150,
        'total_return': 0.15,
        'trades': [],
        'daily_values': [
            {'date': datetime.now(), 'portfolio_value': 1000, 'returns': 0},
            {'date': datetime.now() + timedelta(days=1), 'portfolio_value': 1050, 'returns': 0.05},
            {'date': datetime.now() + timedelta(days=2), 'portfolio_value': 1150, 'returns': 0.095}
        ],
        'total_fees': 10
    }
    
    metrics = simulator.calculate_metrics(mock_results)
    print(f"✓ Calculated metrics: Sharpe={metrics['sharpe_ratio']:.2f}, MaxDD={metrics['max_drawdown']:.2%}")
    
    return True

def main():
    print("Setting up test environment for trading simulation...")
    
    # Create mock data
    create_mock_evaluation_results()
    create_mock_predictions()
    create_mock_model_weights()
    
    # Run basic tests
    if test_basic_simulation():
        print("\n✅ All tests passed! Trading simulation is ready to use.")
        print("\nYou can now run:")
        print("  ./simulate_trading.sh --months 3 --charts")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")

if __name__ == "__main__":
    main()