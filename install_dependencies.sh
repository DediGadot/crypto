#!/bin/bash

# =============================================================================
# ML Crypto Trading - Dependency Installation Script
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

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo -e "${BLUE}"
    echo "============================================================================="
    echo "  ML Crypto Trading - Dependency Installation"
    echo "============================================================================="
    echo -e "${NC}"
}

detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        if command -v apt-get &> /dev/null; then
            echo "ubuntu"
        elif command -v yum &> /dev/null; then
            echo "centos"
        elif command -v pacman &> /dev/null; then
            echo "arch"
        else
            echo "linux"
        fi
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        echo "macos"
    else
        echo "unknown"
    fi
}

install_system_dependencies() {
    local os_type=$(detect_os)
    
    log_info "Installing system dependencies for $os_type..."
    
    case $os_type in
        "ubuntu")
            log_info "Installing TA-Lib system library..."
            sudo apt-get update
            sudo apt-get install -y build-essential wget
            
            # Install TA-Lib from source
            cd /tmp
            wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
            tar -xzf ta-lib-0.4.0-src.tar.gz
            cd ta-lib/
            ./configure --prefix=/usr
            make
            sudo make install
            sudo ldconfig
            cd -
            ;;
        "macos")
            log_info "Installing TA-Lib using Homebrew..."
            if ! command -v brew &> /dev/null; then
                log_error "Homebrew not found. Please install Homebrew first."
                exit 1
            fi
            brew install ta-lib
            ;;
        "centos")
            log_info "Installing TA-Lib system library..."
            sudo yum groupinstall -y "Development Tools"
            sudo yum install -y wget
            
            # Install TA-Lib from source
            cd /tmp
            wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
            tar -xzf ta-lib-0.4.0-src.tar.gz
            cd ta-lib/
            ./configure --prefix=/usr
            make
            sudo make install
            sudo ldconfig
            cd -
            ;;
        *)
            log_warning "Unknown OS. You may need to install TA-Lib manually."
            log_info "Please visit: https://ta-lib.org/install/"
            ;;
    esac
}

install_python_dependencies() {
    local install_level="$1"
    
    log_info "Installing Python dependencies (level: $install_level)..."
    
    # Upgrade pip first
    python3 -m pip install --upgrade pip
    
    case $install_level in
        "minimal")
            log_info "Installing minimal dependencies..."
            python3 -m pip install -r requirements-core.txt
            ;;
        "full")
            log_info "Installing core dependencies..."
            python3 -m pip install -r requirements-core.txt
            
            log_info "Installing advanced ML dependencies..."
            python3 -m pip install xgboost lightgbm
            
            # Try to install TA-Lib Python wrapper
            if python3 -c "import talib" 2>/dev/null; then
                log_success "TA-Lib already installed"
            else
                log_info "Installing TA-Lib Python wrapper..."
                if python3 -m pip install ta-lib; then
                    log_success "TA-Lib installed successfully"
                else
                    log_warning "TA-Lib installation failed. Continuing without it."
                    log_info "The system will use pandas-ta as fallback"
                fi
            fi
            
            log_info "Installing pandas-ta as fallback..."
            python3 -m pip install pandas-ta
            ;;
        "no-compile")
            log_info "Installing dependencies without compilation-heavy packages..."
            python3 -m pip install -r requirements-core.txt
            python3 -m pip install pandas-ta
            log_warning "Skipping TA-Lib, XGBoost. Using fallback implementations."
            ;;
    esac
}

test_installation() {
    log_info "Testing installation..."
    
    python3 -c "
import sys
import pandas as pd
import numpy as np
import requests
import optuna
import sklearn
print('✅ Core dependencies working')

try:
    import xgboost
    print('✅ XGBoost available')
except ImportError:
    print('⚠️ XGBoost not available')

try:
    import talib
    print('✅ TA-Lib available')
except ImportError:
    print('⚠️ TA-Lib not available (using pandas-ta fallback)')

try:
    import pandas_ta
    print('✅ Pandas-TA available')
except ImportError:
    print('⚠️ Pandas-TA not available')

print('\\n🎯 Installation test completed!')
"
}

show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

OPTIONS:
    minimal     - Install only core dependencies (fastest)
    full        - Install all dependencies including TA-Lib (recommended)
    no-compile  - Install without compilation-heavy packages
    system-only - Install only system dependencies
    test        - Test current installation
    
If no option is provided, 'full' installation will be attempted.

EXAMPLES:
    $0              # Full installation
    $0 minimal      # Minimal installation
    $0 no-compile   # Skip compilation-heavy packages
    $0 test         # Test current installation
EOF
}

main() {
    print_header
    
    local install_type="${1:-full}"
    
    case $install_type in
        "minimal")
            install_python_dependencies "minimal"
            test_installation
            ;;
        "full")
            install_system_dependencies
            install_python_dependencies "full"
            test_installation
            ;;
        "no-compile")
            install_python_dependencies "no-compile"
            test_installation
            ;;
        "system-only")
            install_system_dependencies
            ;;
        "test")
            test_installation
            ;;
        "help"|"-h"|"--help")
            show_usage
            ;;
        *)
            log_error "Unknown option: $install_type"
            show_usage
            exit 1
            ;;
    esac
    
    log_success "Installation completed!"
    echo ""
    log_info "You can now run the ML evaluation script:"
    log_info "  ./run_ml_evaluation.sh --coins 10 --algorithms fast --tuning quick"
}

main "$@"