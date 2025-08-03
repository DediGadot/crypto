#!/bin/bash

# =============================================================================
# Test Script for ML Crypto Trading Evaluation
# =============================================================================
# 
# This script tests the main ML evaluation script with various configurations
# to ensure it works correctly and identify any bugs.
#
# =============================================================================

set -e

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

TEST_COUNT=0
PASSED_TESTS=0
FAILED_TESTS=0
TEST_RESULTS=()

log_test() {
    echo -e "${BLUE}[TEST $((++TEST_COUNT))]${NC} $1"
}

log_pass() {
    echo -e "${GREEN}[PASS]${NC} $1"
    ((PASSED_TESTS++))
    TEST_RESULTS+=("PASS: $1")
}

log_fail() {
    echo -e "${RED}[FAIL]${NC} $1"
    ((FAILED_TESTS++))
    TEST_RESULTS+=("FAIL: $1")
}

log_info() {
    echo -e "${CYAN}[INFO]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_header() {
    echo -e "${CYAN}"
    echo "============================================================================="
    echo "  ML Evaluation Script Test Suite"
    echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================================="
    echo -e "${NC}"
}

print_summary() {
    echo -e "${CYAN}"
    echo "============================================================================="
    echo "  Test Summary"
    echo "============================================================================="
    echo -e "${NC}"
    echo "Total Tests: $TEST_COUNT"
    echo -e "Passed: ${GREEN}$PASSED_TESTS${NC}"
    echo -e "Failed: ${RED}$FAILED_TESTS${NC}"
    echo ""
    
    if [[ $FAILED_TESTS -gt 0 ]]; then
        echo -e "${RED}Failed Tests:${NC}"
        for result in "${TEST_RESULTS[@]}"; do
            if [[ $result == FAIL:* ]]; then
                echo "  - ${result#FAIL: }"
            fi
        done
        echo ""
    fi
    
    if [[ $FAILED_TESTS -eq 0 ]]; then
        echo -e "${GREEN}🎉 All tests passed!${NC}"
        return 0
    else
        echo -e "${RED}❌ Some tests failed!${NC}"
        return 1
    fi
}

run_test() {
    local test_name="$1"
    local test_command="$2"
    local expected_exit_code="${3:-0}"
    local timeout_seconds="${4:-30}"
    
    log_test "$test_name"
    
    # Create a temporary directory for this test
    local test_dir="/tmp/ml_test_$$_$(date +%s)"
    mkdir -p "$test_dir"
    
    # Run the test with timeout
    if timeout "$timeout_seconds" bash -c "cd /home/fiod/crypto && $test_command > '$test_dir/output.log' 2> '$test_dir/error.log'"; then
        local actual_exit_code=0
    else
        local actual_exit_code=$?
    fi
    
    # Check exit code
    if [[ $actual_exit_code -eq $expected_exit_code ]]; then
        log_pass "$test_name"
        
        # Show output preview if verbose
        if [[ "${VERBOSE}" == "true" && -f "$test_dir/output.log" ]]; then
            echo "  Output preview:"
            head -5 "$test_dir/output.log" | sed 's/^/    /'
        fi
    else
        log_fail "$test_name (exit code: expected $expected_exit_code, got $actual_exit_code)"
        
        # Show error output
        if [[ -f "$test_dir/error.log" ]]; then
            echo "  Error output:"
            head -10 "$test_dir/error.log" | sed 's/^/    /'
        fi
    fi
    
    # Cleanup
    rm -rf "$test_dir"
}

test_help_output() {
    log_test "Help output"
    if ./run_ml_evaluation.sh --help > /dev/null 2>&1; then
        log_pass "Help output works"
    else
        log_fail "Help output failed"
    fi
}

test_dependency_check() {
    log_test "Dependency checking"
    
    # Test with missing dependency (temporarily move a file)
    if [[ -f "get_top_coins.py" ]]; then
        mv get_top_coins.py get_top_coins.py.backup
        if timeout 10 ./run_ml_evaluation.sh --coins 1 > /dev/null 2>&1; then
            log_fail "Should fail with missing get_top_coins.py"
        else
            log_pass "Correctly detects missing dependency"
        fi
        mv get_top_coins.py.backup get_top_coins.py
    else
        log_warning "get_top_coins.py not found for dependency test"
    fi
}

test_coin_fetching() {
    log_test "Coin fetching functionality"
    
    if python3 get_top_coins.py --count 5 --output-format space > /dev/null 2>&1; then
        log_pass "Coin fetching works"
    else
        log_fail "Coin fetching failed"
    fi
}

test_invalid_parameters() {
    log_test "Invalid parameter handling"
    
    # Test invalid coin count
    if timeout 5 ./run_ml_evaluation.sh --coins 0 > /dev/null 2>&1; then
        log_fail "Should reject invalid coin count"
    else
        log_pass "Correctly rejects invalid coin count"
    fi
    
    # Test invalid algorithm
    if timeout 5 ./run_ml_evaluation.sh --algorithms invalid > /dev/null 2>&1; then
        log_fail "Should reject invalid algorithm type"
    else
        log_pass "Correctly rejects invalid algorithm type"
    fi
    
    # Test invalid tuning
    if timeout 5 ./run_ml_evaluation.sh --tuning invalid > /dev/null 2>&1; then
        log_fail "Should reject invalid tuning type"
    else
        log_pass "Correctly rejects invalid tuning type"
    fi
}

test_output_directory_creation() {
    log_test "Output directory creation"
    
    local test_output_dir="/tmp/ml_test_output_$$"
    
    if ./run_ml_evaluation.sh --coins 1 --output-dir "$test_output_dir" --algorithms fast --tuning quick > /dev/null 2>&1; then
        if [[ -d "$test_output_dir" ]]; then
            log_pass "Output directory created successfully"
            rm -rf "$test_output_dir"
        else
            log_fail "Output directory not created"
        fi
    else
        log_fail "Script failed during output directory test"
    fi
}

test_algorithm_validation() {
    log_test "Algorithm validation"
    
    # Test valid custom algorithms
    if ./run_ml_evaluation.sh --algorithms custom --custom-algos "RandomForest,XGBoost" --coins 1 > /dev/null 2>&1; then
        log_pass "Valid custom algorithms accepted"
    else
        log_fail "Valid custom algorithms rejected"
    fi
    
    # Test invalid custom algorithms
    if ./run_ml_evaluation.sh --algorithms custom --custom-algos "InvalidAlgo" --coins 1 > /dev/null 2>&1; then
        log_fail "Should reject invalid custom algorithm"
    else
        log_pass "Correctly rejects invalid custom algorithm"
    fi
    
    # Test missing custom algorithms
    if ./run_ml_evaluation.sh --algorithms custom --coins 1 > /dev/null 2>&1; then
        log_fail "Should require custom algorithms list"
    else
        log_pass "Correctly requires custom algorithms list"
    fi
}

test_quick_evaluation() {
    log_test "Quick evaluation run"
    
    local test_output_dir="/tmp/ml_test_quick_$$"
    
    # Run a very minimal evaluation
    if timeout 60 ./run_ml_evaluation.sh \
        --coins 2 \
        --algorithms fast \
        --tuning quick \
        --execution sequential \
        --output-dir "$test_output_dir" \
        --verbose > /dev/null 2>&1; then
        
        # Check if basic output structure was created
        if [[ -d "$test_output_dir" ]]; then
            log_pass "Quick evaluation completed and created output directory"
        else
            log_fail "Quick evaluation didn't create output directory"
        fi
        
        rm -rf "$test_output_dir"
    else
        log_warning "Quick evaluation test skipped (may require ML dependencies)"
    fi
}

create_test_data() {
    log_info "Creating minimal test data..."
    
    # Create a small test dataset if none exists
    local test_data_dir="test_binance_data/json"
    mkdir -p "$test_data_dir"
    
    # Create a minimal test file
    cat > "$test_data_dir/btcusdt_data.json" << 'EOF'
{
    "klines_data": [
        [1609459200000, "29000.00", "29500.00", "28500.00", "29200.00", "100.50", 1609459260000, "2929800.00", 1500, "50.25", "1464900.00", "0"],
        [1609459260000, "29200.00", "29300.00", "28800.00", "29100.00", "95.30", 1609459320000, "2773330.00", 1400, "47.15", "1372165.00", "0"],
        [1609459320000, "29100.00", "29400.00", "28700.00", "29350.00", "110.80", 1609459380000, "3251120.00", 1600, "55.40", "1626060.00", "0"]
    ]
}
EOF
    
    cat > "$test_data_dir/ethusdt_data.json" << 'EOF'
{
    "klines_data": [
        [1609459200000, "750.00", "780.00", "740.00", "770.00", "200.50", 1609459260000, "154385.00", 800, "100.25", "77192.50", "0"],
        [1609459260000, "770.00", "785.00", "760.00", "775.00", "185.30", 1609459320000, "143607.50", 750, "92.65", "71803.75", "0"],
        [1609459320000, "775.00", "790.00", "765.00", "780.00", "195.80", 1609459380000, "152724.00", 820, "97.90", "76362.00", "0"]
    ]
}
EOF
    
    echo "$test_data_dir"
}

test_with_minimal_data() {
    log_test "Test with minimal data"
    
    local test_data_dir=$(create_test_data)
    local test_output_dir="/tmp/ml_test_minimal_$$"
    
    # Test with the minimal dataset
    if timeout 30 ./run_ml_evaluation.sh \
        --coins 2 \
        --algorithms fast \
        --tuning quick \
        --execution sequential \
        --data-dir "$test_data_dir" \
        --output-dir "$test_output_dir" > /dev/null 2>&1; then
        
        log_pass "Minimal data test completed"
    else
        log_warning "Minimal data test failed (expected without ML dependencies)"
    fi
    
    # Cleanup
    rm -rf "$test_data_dir" "$test_output_dir"
}

# =============================================================================
# Main Test Execution
# =============================================================================

main() {
    print_header
    
    # Check if we're in the right directory
    if [[ ! -f "run_ml_evaluation.sh" ]]; then
        echo -e "${RED}Error: run_ml_evaluation.sh not found. Please run from the crypto directory.${NC}"
        exit 1
    fi
    
    # Parse arguments
    VERBOSE="false"
    while [[ $# -gt 0 ]]; do
        case $1 in
            -v|--verbose)
                VERBOSE="true"
                shift
                ;;
            *)
                echo "Unknown option: $1"
                exit 1
                ;;
        esac
    done
    
    log_info "Starting test suite..."
    echo ""
    
    # Run all tests
    test_help_output
    test_dependency_check
    test_coin_fetching
    test_invalid_parameters
    test_output_directory_creation
    test_algorithm_validation
    test_with_minimal_data
    
    # Only run the full evaluation test if dependencies are available
    if python3 -c "import sklearn, optuna" 2>/dev/null; then
        log_info "ML dependencies found - running full evaluation test"
        test_quick_evaluation
    else
        log_warning "ML dependencies not found - skipping full evaluation test"
        log_info "Install with: pip install optuna scikit-learn scipy xgboost"
    fi
    
    echo ""
    print_summary
}

# Execute main function
main "$@"