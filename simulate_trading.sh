#!/bin/bash

# =============================================================================
# Trading Simulation Wrapper Script
# Run this after run_ml_evaluation.sh to simulate real trading
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo -e "${BLUE}"
    echo "============================================================================="
    echo "  Crypto Trading Simulation - Post ML Evaluation"
    echo "============================================================================="
    echo -e "${NC}"
}

show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

OPTIONS:
    --months NUM        Number of months to simulate (default: 24)
    --charts            Generate visualization charts
    --output FILE       Output report filename (default: trading_simulation_report.md)
    --help              Show this help message

EXAMPLES:
    $0                          # Run with defaults (24 months)
    $0 --months 12 --charts    # Run 12 months with charts
    $0 --months 6 --output custom_report.md

This script should be run AFTER run_ml_evaluation.sh has completed successfully.
EOF
}

# Default values
MONTHS=24
CHARTS=""
OUTPUT="trading_simulation_report.md"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --months)
            MONTHS="$2"
            shift 2
            ;;
        --charts)
            CHARTS="--visualizations"
            shift
            ;;
        --output)
            OUTPUT="$2"
            shift 2
            ;;
        --help|-h)
            show_usage
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            show_usage
            exit 1
            ;;
    esac
done

print_header

# Check if ML evaluation has been run
if ! ls ml_evaluation_*.json 1> /dev/null 2>&1; then
    log_error "No ML evaluation results found!"
    log_info "Please run ./run_ml_evaluation.sh first"
    exit 1
fi

# Check if model weights exist
if [ ! -d "model_weights" ]; then
    log_error "Model weights directory not found!"
    log_info "Please run ./run_ml_evaluation.sh first"
    exit 1
fi

log_info "Starting trading simulation..."
log_info "Simulation period: Last $MONTHS months"
log_info "Output file: $OUTPUT"

# Run the simulation
if python3 run_trading_simulation.py \
    --months $MONTHS \
    --output "$OUTPUT" \
    $CHARTS; then
    
    log_success "Trading simulation completed successfully!"
    
    # Display quick summary
    echo ""
    echo -e "${GREEN}═══ Quick Summary ═══${NC}"
    
    # Extract key metrics from the report
    if [ -f "$OUTPUT" ]; then
        avg_return=$(grep -E "Average Return \(with fees\)" "$OUTPUT" | head -1 | grep -oE "[-+]?[0-9]*\.?[0-9]+%" || echo "N/A")
        echo -e "Average Monthly Return (with fees): ${YELLOW}$avg_return${NC}"
        
        total_periods=$(grep -E "Total Periods Simulated" "$OUTPUT" | grep -oE "[0-9]+" || echo "N/A")
        echo -e "Total Periods Simulated: ${YELLOW}$total_periods${NC}"
        
        echo ""
        log_info "Full report saved to: $OUTPUT"
        
        if [[ -n "$CHARTS" ]]; then
            log_info "Charts saved to: trading_charts/"
        fi
    fi
    
else
    log_error "Trading simulation failed!"
    exit 1
fi

echo ""
log_info "Next steps:"
log_info "1. Review the full report: cat $OUTPUT"
log_info "2. View the charts (if generated): ls trading_charts/"
log_info "3. Run with different parameters to test various scenarios"