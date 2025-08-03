#!/bin/bash

# =============================================================================
# Demo Script - ML Crypto Trading Evaluation
# =============================================================================

echo "🚀 ML Crypto Trading Evaluation Demo"
echo "======================================"
echo ""

# Test 1: Show help
echo "📚 1. Displaying help information:"
./run_ml_evaluation.sh --help | head -15
echo ""

# Test 2: Fetch top coins
echo "💰 2. Fetching top 5 coins by market cap:"
python3 get_top_coins.py --count 5
echo ""

# Test 3: Show available algorithms and tuning options
echo "🤖 3. Available configurations:"
echo "   Algorithms: all, fast, custom"
echo "   - all: RandomForest, XGBoost, LSTM, DQN, Ensemble"
echo "   - fast: RandomForest, XGBoost"
echo "   - custom: specify your own"
echo ""
echo "   Tuning: quick, comprehensive, adaptive"
echo "   - quick: 50 trials, 30 min timeout"
echo "   - comprehensive: 500 trials, 2 hour timeout"
echo "   - adaptive: 200 trials, 1 hour timeout, smart pruning"
echo ""

# Test 4: Demonstrate minimal execution
echo "⚡ 4. Running minimal evaluation (1 coin, fast algorithms, quick tuning):"
echo "   Command: ./run_ml_evaluation.sh --coins 1 --algorithms fast --tuning quick"
echo ""

# Show what the command would output (first few lines)
timeout 15 ./run_ml_evaluation.sh --coins 1 --algorithms fast --tuning quick 2>&1 | head -20
echo "   [Output truncated - script continues with ML training...]"
echo ""

# Test 5: Show output structure
echo "📁 5. Output structure created:"
if [[ -d "ml_results_"* ]]; then
    latest_dir=$(ls -1t ml_results_* | head -1)
    echo "   Latest results directory: $latest_dir"
    if [[ -d "$latest_dir" ]]; then
        echo "   Contents:"
        find "$latest_dir" -type f -printf "   📄 %P\n" | head -10
    fi
else
    echo "   (No results directories found - run the script to generate)"
fi
echo ""

echo "✅ Demo completed!"
echo ""
echo "🎯 To run a full evaluation:"
echo "   ./run_ml_evaluation.sh --coins 20 --algorithms all --tuning adaptive"
echo ""
echo "📖 For more options:"
echo "   ./run_ml_evaluation.sh --help"