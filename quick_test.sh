#!/bin/bash

# Quick test of the ML evaluation script

echo "Testing ML evaluation script..."

# Test 1: Help
echo "1. Testing help output..."
if ./run_ml_evaluation.sh --help > /dev/null 2>&1; then
    echo "✅ Help works"
else
    echo "❌ Help failed"
fi

# Test 2: Coin fetching
echo "2. Testing coin fetching..."
if python3 get_top_coins.py --count 3 > /dev/null 2>&1; then
    echo "✅ Coin fetching works"
else
    echo "❌ Coin fetching failed"
fi

# Test 3: Invalid parameters
echo "3. Testing invalid parameter handling..."
if ./run_ml_evaluation.sh --coins 0 > /dev/null 2>&1; then
    echo "❌ Should reject invalid coin count"
else
    echo "✅ Correctly rejects invalid parameters"
fi

# Test 4: Basic execution (minimal test)
echo "4. Testing basic execution..."
output_dir="/tmp/ml_test_$$"
if timeout 30 ./run_ml_evaluation.sh --coins 1 --algorithms fast --tuning quick --output-dir "$output_dir" > /dev/null 2>&1; then
    if [[ -d "$output_dir" ]]; then
        echo "✅ Basic execution works and creates output directory"
        rm -rf "$output_dir"
    else
        echo "⚠️ Execution completed but no output directory created"
    fi
else
    echo "⚠️ Basic execution test failed (may require ML dependencies)"
fi

echo "Quick test completed!"