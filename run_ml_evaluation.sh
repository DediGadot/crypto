#!/bin/bash

# =============================================================================
# Comprehensive ML Crypto Trading Evaluation Script
# =============================================================================
# 
# This script runs machine learning algorithms with hyperparameter tuning
# on historical cryptocurrency data for the top N coins by market cap.
#
# Features:
# - Market cap based coin selection
# - Multiple algorithm options (all, fast, custom)
# - Flexible hyperparameter tuning (quick, comprehensive, adaptive)
# - Multiple output formats (console, markdown, model weights)
# - Parallel or sequential execution
#
# Author: Claude Code Assistant
# =============================================================================

set -e  # Exit on any error

# =============================================================================
# Configuration and Default Values
# =============================================================================

# Script metadata
SCRIPT_NAME="ML Crypto Evaluation"
SCRIPT_VERSION="1.0.0"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')

# Default configuration
DEFAULT_COINS=50
DEFAULT_ALGORITHMS="fast"
DEFAULT_TUNING="adaptive"
DEFAULT_EXECUTION="sequential"
DEFAULT_DATA_DIR="binance_historical_data/json"
DEFAULT_OUTPUT_DIR="ml_results_${TIMESTAMP}"

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# =============================================================================
# Utility Functions
# =============================================================================

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1" >&2
}

log_debug() {
    if [[ "${VERBOSE}" == "true" ]]; then
        echo -e "${PURPLE}[DEBUG]${NC} $1"
    fi
}

print_header() {
    echo -e "${CYAN}"
    echo "============================================================================="
    echo "  $SCRIPT_NAME v$SCRIPT_VERSION"
    echo "  Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================================="
    echo -e "${NC}"
}

print_separator() {
    echo -e "${CYAN}${1:-"-----------------------------------------------------------------------------"}${NC}"
}

show_help() {
    cat << EOF
$SCRIPT_NAME v$SCRIPT_VERSION

USAGE:
    $0 [OPTIONS]

OPTIONS:
    -n, --coins NUM         Number of top coins to evaluate (default: $DEFAULT_COINS)
    -a, --algorithms TYPE   Algorithm selection: all|fast|custom (default: $DEFAULT_ALGORITHMS)
        --custom-algos LIST Comma-separated list of algorithms (if --algorithms=custom)
                           Available: RandomForest,XGBoost,LSTM,DQN,Ensemble
    -t, --tuning TYPE       Hyperparameter tuning: quick|comprehensive|adaptive (default: $DEFAULT_TUNING)
    -e, --execution TYPE    Execution mode: sequential|parallel (default: $DEFAULT_EXECUTION)
    -d, --data-dir DIR      Historical data directory (default: $DEFAULT_DATA_DIR)
    -o, --output-dir DIR    Output directory (default: $DEFAULT_OUTPUT_DIR)
    --max-time MINUTES      Maximum execution time in minutes (default: no limit)
    --memory-limit GB       Memory limit in GB (default: no limit)
    -v, --verbose           Enable verbose output
    -h, --help              Show this help message

ALGORITHM TYPES:
    all         - Run all available algorithms (RandomForest, XGBoost, LSTM, DQN, Ensemble)
    fast        - Run faster algorithms only (RandomForest, XGBoost)
    custom      - Run custom selection (specify with --custom-algos)

TUNING TYPES:
    quick       - Quick hyperparameter search (50-100 trials)
    comprehensive - Extensive hyperparameter search (500+ trials)
    adaptive    - Smart adaptive search based on initial performance

EXECUTION MODES:
    sequential  - Run one algorithm at a time (lower memory usage)
    parallel    - Run multiple algorithms simultaneously (faster but more memory)

EXAMPLES:
    # Basic run with defaults (top 50 coins, fast algorithms, adaptive tuning)
    $0

    # Quick evaluation of top 20 coins
    $0 --coins 20 --tuning quick

    # Comprehensive evaluation with all algorithms in parallel
    $0 --coins 30 --algorithms all --tuning comprehensive --execution parallel

    # Custom algorithm selection
    $0 --algorithms custom --custom-algos "RandomForest,XGBoost" --coins 10

    # Limited time and memory
    $0 --max-time 120 --memory-limit 8

EOF
}

check_dependencies() {
    log_info "Checking dependencies..."
    
    local missing_deps=()
    
    # Check Python
    if ! command -v python3 &> /dev/null; then
        missing_deps+=("python3")
    fi
    
    # Check required Python scripts
    if [[ ! -f "get_top_coins.py" ]]; then
        missing_deps+=("get_top_coins.py")
    fi
    
    if [[ ! -f "ml_comprehensive_evaluation.py" ]]; then
        missing_deps+=("ml_comprehensive_evaluation.py")
    fi
    
    # Check data directory
    if [[ ! -d "$DATA_DIR" ]]; then
        log_warning "Data directory $DATA_DIR not found"
    fi
    
    if [[ ${#missing_deps[@]} -gt 0 ]]; then
        log_error "Missing dependencies: ${missing_deps[*]}"
        exit 1
    fi
    
    log_success "All dependencies found"
}

validate_algorithms() {
    local algo_type="$1"
    local custom_list="$2"
    
    case "$algo_type" in
        "all"|"fast")
            return 0
            ;;
        "custom")
            if [[ -z "$custom_list" ]]; then
                log_error "Custom algorithms list is required when using --algorithms=custom"
                exit 1
            fi
            # Validate each algorithm in the list
            IFS=',' read -ra ALGOS <<< "$custom_list"
            local valid_algos=("RandomForest" "XGBoost" "LSTM" "DQN" "Ensemble")
            for algo in "${ALGOS[@]}"; do
                if [[ ! " ${valid_algos[*]} " =~ " ${algo} " ]]; then
                    log_error "Invalid algorithm: $algo. Valid options: ${valid_algos[*]}"
                    exit 1
                fi
            done
            return 0
            ;;
        *)
            log_error "Invalid algorithm type: $algo_type. Use: all|fast|custom"
            exit 1
            ;;
    esac
}

get_algorithm_list() {
    local algo_type="$1"
    local custom_list="$2"
    
    case "$algo_type" in
        "all")
            echo "RandomForest,XGBoost,LSTM,DQN,Ensemble"
            ;;
        "fast")
            echo "RandomForest,XGBoost"
            ;;
        "custom")
            echo "$custom_list"
            ;;
    esac
}

get_tuning_params() {
    local tuning_type="$1"
    
    case "$tuning_type" in
        "quick")
            echo "--n-trials 50 --timeout 1800"  # 50 trials, 30 min timeout
            ;;
        "comprehensive")
            echo "--n-trials 500 --timeout 7200"  # 500 trials, 2 hour timeout
            ;;
        "adaptive")
            echo "--n-trials 200 --timeout 3600 --adaptive"  # 200 trials, 1 hour timeout, adaptive
            ;;
        *)
            log_error "Invalid tuning type: $tuning_type"
            exit 1
            ;;
    esac
}

create_output_directories() {
    log_info "Creating output directories..."
    
    mkdir -p "$OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR/models"
    mkdir -p "$OUTPUT_DIR/logs"
    mkdir -p "$OUTPUT_DIR/reports"
    mkdir -p "$OUTPUT_DIR/plots"
    
    log_success "Output directories created in: $OUTPUT_DIR"
}

fetch_top_coins() {
    local num_coins="$1"
    
    # Send log message to stderr so it doesn't interfere with function output
    log_info "Fetching top $num_coins cryptocurrencies by market cap..." >&2
    
    # Capture the output without mixing it with log messages
    local top_coins_output
    if top_coins_output=$(python3 get_top_coins.py --count "$num_coins" --data-dir "$DATA_DIR" --output-format space 2>/dev/null); then
        echo "$top_coins_output"
    else
        log_error "Failed to fetch top coins" >&2
        exit 1
    fi
}

run_ml_evaluation() {
    local symbols="$1"
    local algorithms="$2"
    local tuning_params="$3"
    local execution_mode="$4"
    
    log_info "Starting ML evaluation..."
    log_info "Symbols: $symbols"
    log_info "Algorithms: $algorithms"
    log_info "Execution mode: $execution_mode"
    
    # Prepare command
    local cmd="python3 ml_comprehensive_evaluation.py"
    cmd+=" --symbols \"$symbols\""
    cmd+=" --algorithms \"$algorithms\""
    cmd+=" --output-dir \"$OUTPUT_DIR\""
    cmd+=" --data-dir \"$DATA_DIR\""
    cmd+=" $tuning_params"
    
    if [[ "$execution_mode" == "parallel" ]]; then
        cmd+=" --parallel"
    fi
    
    if [[ "$VERBOSE" == "true" ]]; then
        cmd+=" --verbose"
    fi
    
    # Add resource limits if specified
    if [[ -n "$MAX_TIME" ]]; then
        cmd+=" --max-time $MAX_TIME"
    fi
    
    if [[ -n "$MEMORY_LIMIT" ]]; then
        cmd+=" --memory-limit $MEMORY_LIMIT"
    fi
    
    log_debug "Executing: $cmd"
    
    # Execute the command
    if eval "$cmd"; then
        log_success "ML evaluation completed successfully"
        return 0
    else
        log_error "ML evaluation failed"
        return 1
    fi
}

generate_markdown_report() {
    local results_file="$1"
    local markdown_file="$OUTPUT_DIR/ML_Evaluation_Report_${TIMESTAMP}.md"
    
    log_info "Generating markdown report..."
    
    cat > "$markdown_file" << EOF
# ML Crypto Trading Evaluation Report

**Generated:** $(date '+%Y-%m-%d %H:%M:%S')  
**Script Version:** $SCRIPT_VERSION  
**Configuration:**
- Top Coins: $COINS
- Algorithms: $ALGORITHMS
- Tuning: $TUNING
- Execution: $EXECUTION

## Evaluation Parameters

| Parameter | Value |
|-----------|-------|
| Number of Coins | $COINS |
| Algorithm Selection | $ALGORITHMS |
| Hyperparameter Tuning | $TUNING |
| Execution Mode | $EXECUTION |
| Data Directory | $DATA_DIR |
| Output Directory | $OUTPUT_DIR |

## Results Summary

EOF

    # Add results table if available
    if [[ -f "$results_file" ]]; then
        echo "## Detailed Results" >> "$markdown_file"
        echo "" >> "$markdown_file"
        echo '```' >> "$markdown_file"
        cat "$results_file" >> "$markdown_file"
        echo '```' >> "$markdown_file"
    else
        echo "Results file not found: $results_file" >> "$markdown_file"
    fi
    
    # Add configuration details
    cat >> "$markdown_file" << EOF

## Execution Details

### Command Executed
\`\`\`bash
$0 $(printf '%q ' "$@")
\`\`\`

### Output Structure
\`\`\`
$OUTPUT_DIR/
├── models/          # Trained model weights and parameters
├── logs/           # Execution logs
├── reports/        # Result tables and analysis
└── plots/          # Performance visualizations
\`\`\`

### Files Generated
EOF

    # List generated files
    find "$OUTPUT_DIR" -type f -printf "- %P\n" >> "$markdown_file"
    
    log_success "Markdown report generated: $markdown_file"
}

cleanup_on_exit() {
    log_info "Cleaning up..."
    # Add any cleanup tasks here
}

monitor_resources() {
    if [[ "$VERBOSE" == "true" ]]; then
        while true; do
            local mem_usage=$(free -h | awk '/^Mem:/ {print $3 "/" $2}')
            local cpu_usage=$(top -bn1 | grep "Cpu(s)" | awk '{print $2}' | sed 's/%us,//')
            log_debug "Resources - Memory: $mem_usage, CPU: ${cpu_usage}%"
            sleep 30
        done &
        MONITOR_PID=$!
    fi
}

stop_monitoring() {
    if [[ -n "$MONITOR_PID" ]]; then
        kill $MONITOR_PID 2>/dev/null || true
    fi
}

# =============================================================================
# Main Execution
# =============================================================================

main() {
    # Set up exit handlers
    trap cleanup_on_exit EXIT
    trap 'stop_monitoring; exit 130' INT TERM
    
    print_header
    
    # Parse command line arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            -n|--coins)
                COINS="$2"
                shift 2
                ;;
            -a|--algorithms)
                ALGORITHMS="$2"
                shift 2
                ;;
            --custom-algos)
                CUSTOM_ALGORITHMS="$2"
                shift 2
                ;;
            -t|--tuning)
                TUNING="$2"
                shift 2
                ;;
            -e|--execution)
                EXECUTION="$2"
                shift 2
                ;;
            -d|--data-dir)
                DATA_DIR="$2"
                shift 2
                ;;
            -o|--output-dir)
                OUTPUT_DIR="$2"
                shift 2
                ;;
            --max-time)
                MAX_TIME="$2"
                shift 2
                ;;
            --memory-limit)
                MEMORY_LIMIT="$2"
                shift 2
                ;;
            -v|--verbose)
                VERBOSE="true"
                shift
                ;;
            -h|--help)
                show_help
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                show_help
                exit 1
                ;;
        esac
    done
    
    # Set defaults for unspecified options
    COINS="${COINS:-$DEFAULT_COINS}"
    ALGORITHMS="${ALGORITHMS:-$DEFAULT_ALGORITHMS}"
    TUNING="${TUNING:-$DEFAULT_TUNING}"
    EXECUTION="${EXECUTION:-$DEFAULT_EXECUTION}"
    DATA_DIR="${DATA_DIR:-$DEFAULT_DATA_DIR}"
    OUTPUT_DIR="${OUTPUT_DIR:-$DEFAULT_OUTPUT_DIR}"
    VERBOSE="${VERBOSE:-false}"
    
    # Validate inputs
    if ! [[ "$COINS" =~ ^[0-9]+$ ]] || [[ "$COINS" -lt 1 ]]; then
        log_error "Invalid number of coins: $COINS (must be positive integer)"
        exit 1
    fi
    
    validate_algorithms "$ALGORITHMS" "$CUSTOM_ALGORITHMS"
    
    if [[ ! "$TUNING" =~ ^(quick|comprehensive|adaptive)$ ]]; then
        log_error "Invalid tuning type: $TUNING"
        exit 1
    fi
    
    if [[ ! "$EXECUTION" =~ ^(sequential|parallel)$ ]]; then
        log_error "Invalid execution mode: $EXECUTION"
        exit 1
    fi
    
    # Display configuration
    print_separator
    log_info "Configuration:"
    log_info "  Top Coins: $COINS"
    log_info "  Algorithms: $ALGORITHMS"
    if [[ "$ALGORITHMS" == "custom" ]]; then
        log_info "  Custom Algorithms: $CUSTOM_ALGORITHMS"
    fi
    log_info "  Tuning: $TUNING"
    log_info "  Execution: $EXECUTION"
    log_info "  Data Directory: $DATA_DIR"
    log_info "  Output Directory: $OUTPUT_DIR"
    print_separator
    
    # Check dependencies
    check_dependencies
    
    # Create output directories
    create_output_directories
    
    # Start resource monitoring if verbose
    monitor_resources
    
    # Fetch top coins
    log_info "Step 1/4: Fetching top cryptocurrencies..."
    TOP_COINS=$(fetch_top_coins "$COINS")
    if [[ -z "$TOP_COINS" ]]; then
        log_error "No coins fetched"
        exit 1
    fi
    log_success "Fetched $(echo $TOP_COINS | wc -w) coins: $TOP_COINS"
    
    # Prepare algorithm list
    log_info "Step 2/4: Preparing algorithm configuration..."
    ALGORITHM_LIST=$(get_algorithm_list "$ALGORITHMS" "$CUSTOM_ALGORITHMS")
    log_success "Algorithms to run: $ALGORITHM_LIST"
    
    # Prepare tuning parameters
    log_info "Step 3/4: Configuring hyperparameter tuning..."
    TUNING_PARAMS=$(get_tuning_params "$TUNING")
    log_success "Tuning configuration: $TUNING_PARAMS"
    
    # Run ML evaluation
    log_info "Step 4/4: Running ML evaluation..."
    print_separator "Starting ML Evaluation"
    
    if run_ml_evaluation "$TOP_COINS" "$ALGORITHM_LIST" "$TUNING_PARAMS" "$EXECUTION"; then
        print_separator "Evaluation Completed Successfully"
        
        # Generate reports
        log_info "Generating final reports..."
        
        # Find the results file
        RESULTS_FILE=$(find "$OUTPUT_DIR" -name "*.csv" -o -name "*results*.txt" | head -1)
        
        # Generate markdown report
        generate_markdown_report "$RESULTS_FILE"
        
        # Display final summary
        print_separator "Summary"
        log_success "Evaluation completed successfully!"
        log_info "Results saved in: $OUTPUT_DIR"
        log_info "Total execution time: $SECONDS seconds"
        
        # Display results table if available
        if [[ -f "$RESULTS_FILE" ]]; then
            log_info "Results preview:"
            head -20 "$RESULTS_FILE" || true
        fi
        
    else
        log_error "Evaluation failed"
        exit 1
    fi
    
    stop_monitoring
}

# Execute main function with all arguments
main "$@"