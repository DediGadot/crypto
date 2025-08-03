# ML Crypto Trading Evaluation Bash Script

## 🎯 Overview

This comprehensive bash script (`run_ml_evaluation.sh`) automates the execution of machine learning algorithms with hyperparameter tuning on historical cryptocurrency data for the top N coins by market capitalization.

## ✨ Features

- **📊 Market Cap Based Selection**: Automatically fetches top N cryptocurrencies by current market cap
- **🤖 Flexible Algorithm Options**: Choose from all algorithms, fast subset, or custom selection
- **🎛️ Adaptive Hyperparameter Tuning**: Quick, comprehensive, or intelligent adaptive optimization
- **⚡ Execution Modes**: Sequential or parallel processing
- **📋 Multiple Output Formats**: Console table, markdown report, and model weights
- **🔧 Comprehensive Configuration**: Extensive command-line options for customization

## 🚀 Quick Start

### Basic Usage
```bash
# Run with defaults (top 50 coins, fast algorithms, adaptive tuning)
./run_ml_evaluation.sh

# Quick evaluation of top 10 coins
./run_ml_evaluation.sh --coins 10 --tuning quick

# Comprehensive evaluation with all algorithms
./run_ml_evaluation.sh --coins 20 --algorithms all --tuning comprehensive
```

### Advanced Usage
```bash
# Custom algorithm selection
./run_ml_evaluation.sh --algorithms custom --custom-algos "RandomForest,XGBoost" --coins 15

# Parallel execution with resource limits
./run_ml_evaluation.sh --execution parallel --max-time 120 --memory-limit 8

# Custom output directory
./run_ml_evaluation.sh --output-dir "my_results" --data-dir "my_data"
```

## 📋 Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `-n, --coins NUM` | Number of top coins to evaluate | 50 |
| `-a, --algorithms TYPE` | Algorithm selection: all\|fast\|custom | fast |
| `--custom-algos LIST` | Comma-separated algorithm list (for custom) | - |
| `-t, --tuning TYPE` | Hyperparameter tuning: quick\|comprehensive\|adaptive | adaptive |
| `-e, --execution TYPE` | Execution mode: sequential\|parallel | sequential |
| `-d, --data-dir DIR` | Historical data directory | binance_historical_data/json |
| `-o, --output-dir DIR` | Output directory | ml_results_TIMESTAMP |
| `--max-time MINUTES` | Maximum execution time | No limit |
| `--memory-limit GB` | Memory limit | No limit |
| `-v, --verbose` | Enable verbose output | false |
| `-h, --help` | Show help message | - |

## 🤖 Algorithm Types

### All Algorithms (`--algorithms all`)
- **RandomForest**: Ensemble decision trees with bagging
- **XGBoost**: Gradient boosting with advanced regularization  
- **LSTM**: Long Short-Term Memory networks for sequence modeling
- **DQN**: Deep Q-Network for reinforcement learning
- **Ensemble**: Meta-classifier combining multiple algorithms

### Fast Algorithms (`--algorithms fast`)
- **RandomForest**: Quick ensemble method
- **XGBoost**: Efficient gradient boosting

### Custom Selection (`--algorithms custom`)
Specify your own combination with `--custom-algos "RandomForest,XGBoost,LSTM"`

## 🎛️ Hyperparameter Tuning Options

| Type | Trials | Timeout | Description |
|------|--------|---------|-------------|
| **quick** | 50 | 30 min | Fast evaluation for rapid testing |
| **comprehensive** | 500 | 2 hours | Extensive search for maximum accuracy |
| **adaptive** | 200 | 1 hour | Smart adaptive search with pruning |

## 📁 Output Structure

The script creates a timestamped directory with the following structure:

```
ml_results_YYYYMMDD_HHMMSS/
├── models/                    # Trained model weights and parameters
│   ├── RandomForest_BTCUSDT.pkl
│   ├── XGBoost_ETHUSDT.pkl
│   └── ...
├── reports/                   # Result tables and analysis
│   ├── ml_evaluation_results.csv
│   ├── ml_evaluation_results.json
│   └── ML_Evaluation_Report_TIMESTAMP.md
├── logs/                      # Execution logs
│   └── ml_evaluation.log
└── plots/                     # Performance visualizations
    ├── training_curves.png
    └── performance_comparison.png
```

## 📊 Output Formats

### 1. Console Table
Real-time results displayed during execution:
```
============================================================================
COMPREHENSIVE ML EVALUATION RESULTS
============================================================================

Rank Symbol   Algorithm    Test Acc F1 Score Time(s) Confidence Comb Rank
1    BTCUSDT  RandomForest 0.8542   0.8234   45.2    0.9543     1
2    ETHUSDT  XGBoost      0.8456   0.8123   67.8    0.9234     2
```

### 2. Markdown Report
Comprehensive report with timestamp: `ML_Evaluation_Report_TIMESTAMP.md`

### 3. Model Weights
Serialized model files for future use and deployment

## 🔧 Dependencies

### Required Files
- `get_top_coins.py` - Market cap fetching script
- `ml_comprehensive_evaluation.py` - Core ML evaluation pipeline

### Python Dependencies (Optional)
For full functionality, install:
```bash
pip install optuna scikit-learn scipy xgboost tensorflow
```

The script will run with limited functionality if dependencies are missing.

## 🛠️ Configuration Examples

### Development/Testing
```bash
# Quick test with minimal resources
./run_ml_evaluation.sh --coins 3 --algorithms fast --tuning quick
```

### Production Evaluation
```bash
# Full evaluation with comprehensive tuning
./run_ml_evaluation.sh \
  --coins 50 \
  --algorithms all \
  --tuning comprehensive \
  --execution parallel \
  --max-time 480 \
  --memory-limit 16
```

### Research/Experimentation
```bash
# Custom setup for specific research
./run_ml_evaluation.sh \
  --algorithms custom \
  --custom-algos "LSTM,DQN,Ensemble" \
  --coins 20 \
  --tuning adaptive \
  --verbose
```

## 📈 Performance Considerations

### Sequential vs Parallel
- **Sequential**: Lower memory usage, longer execution time
- **Parallel**: Higher memory usage, faster execution time

### Resource Limits
- **Memory**: Set `--memory-limit` to prevent system overload
- **Time**: Use `--max-time` for time-bounded evaluations

### Tuning Strategy
- **Quick**: For rapid prototyping and testing
- **Adaptive**: Best balance of performance and time
- **Comprehensive**: For maximum accuracy (production use)

## 🐛 Troubleshooting

### Common Issues

1. **"No coins fetched"**
   - Check internet connection
   - Verify data directory exists
   - Check API availability

2. **"ML dependencies not available"**
   - Install required packages: `pip install optuna scikit-learn scipy xgboost`
   - Script will run with limited functionality without them

3. **"Permission denied"**
   - Make script executable: `chmod +x run_ml_evaluation.sh`

4. **Script hangs**
   - Use Ctrl+C to interrupt
   - Check resource limits
   - Try sequential execution mode

### Debug Mode
Enable verbose output for detailed execution information:
```bash
./run_ml_evaluation.sh --verbose
```

## 📋 Testing

Run the included test scripts to verify functionality:

```bash
# Quick functionality test
./quick_test.sh

# Demo with examples
./demo_ml_script.sh

# Comprehensive test suite (may require dependencies)
./test_ml_evaluation_script.sh
```

## 🎯 Examples

### Example 1: Quick Evaluation
```bash
./run_ml_evaluation.sh --coins 5 --tuning quick
# Output: Fast evaluation of top 5 coins with RandomForest and XGBoost
```

### Example 2: Research Setup
```bash
./run_ml_evaluation.sh \
  --coins 30 \
  --algorithms all \
  --tuning adaptive \
  --execution parallel \
  --output-dir "research_results"
```

### Example 3: Production Deployment
```bash
./run_ml_evaluation.sh \
  --coins 100 \
  --algorithms custom \
  --custom-algos "RandomForest,XGBoost,Ensemble" \
  --tuning comprehensive \
  --max-time 240 \
  --memory-limit 12
```

## 🔗 Integration

The script integrates seamlessly with:
- **CI/CD Pipelines**: Automated evaluation runs
- **Monitoring Systems**: Performance tracking
- **Research Workflows**: Experimental evaluation
- **Production Systems**: Model training and deployment

## 📝 Notes

- Market cap data is fetched in real-time from CoinGecko API
- Historical data should be in Binance format with `_data.json` naming
- All outputs include timestamps for reproducibility
- Model weights are saved for future deployment
- Results are automatically ranked and compared

## 🚀 Next Steps

After running the evaluation:
1. Review the markdown report for detailed analysis
2. Load saved models for deployment
3. Use results for trading strategy optimization
4. Schedule regular evaluations for continuous improvement

---

**Created by**: ML Crypto Trading Evaluation System  
**Version**: 1.0.0  
**Last Updated**: 2025-08-02