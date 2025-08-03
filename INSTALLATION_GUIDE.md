# Installation Guide - ML Crypto Trading System

## 🚨 TA-Lib Installation Fix

If you got the error about `cannot find -lta-lib`, here are multiple solutions:

## 🎯 **Solution 1: Quick Setup (Recommended)**

Use the automated installation script:

```bash
# Option A: Full installation (includes TA-Lib)
./install_dependencies.sh full

# Option B: Minimal installation (no compilation issues)
./install_dependencies.sh minimal

# Option C: Skip compilation-heavy packages
./install_dependencies.sh no-compile
```

## 🎯 **Solution 2: Manual TA-Lib Installation**

### Ubuntu/Debian:
```bash
# Install system TA-Lib library
sudo apt-get update
sudo apt-get install build-essential wget

# Download and install TA-Lib from source
cd /tmp
wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
tar -xzf ta-lib-0.4.0-src.tar.gz
cd ta-lib/
./configure --prefix=/usr
make
sudo make install
sudo ldconfig

# Now install Python TA-Lib
pip install ta-lib
```

### macOS:
```bash
# Install using Homebrew
brew install ta-lib
pip install ta-lib
```

### CentOS/RHEL:
```bash
# Install system dependencies
sudo yum groupinstall "Development Tools"
sudo yum install wget

# Install TA-Lib from source (same as Ubuntu)
cd /tmp
wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
tar -xzf ta-lib-0.4.0-src.tar.gz
cd ta-lib/
./configure --prefix=/usr
make
sudo make install
sudo ldconfig

# Install Python wrapper
pip install ta-lib
```

## 🎯 **Solution 3: Skip TA-Lib (Easiest)**

If you want to avoid TA-Lib installation issues:

```bash
# Install core dependencies only
pip install -r requirements-core.txt

# The system will use pandas-ta as fallback for technical indicators
```

## 📦 **Installation Options**

### Option 1: Core Dependencies Only
```bash
pip install -r requirements-core.txt
```
**Includes:** Basic ML (scikit-learn, optuna), data processing, visualization

### Option 2: Core + Safe ML Dependencies  
```bash
pip install -r requirements-core.txt
pip install xgboost lightgbm pandas-ta
```
**Includes:** Advanced ML algorithms, technical analysis fallback

### Option 3: Full Installation
```bash
./install_dependencies.sh full
```
**Includes:** Everything including TA-Lib (requires system installation)

## 🧪 **Test Your Installation**

```bash
# Test current installation
./install_dependencies.sh test

# Or test manually
python3 -c "
import pandas as pd
import numpy as np  
import sklearn
import optuna
print('✅ Core ML dependencies working!')

try:
    import xgboost
    print('✅ XGBoost available')
except ImportError:
    print('⚠️ XGBoost not available')

try:
    import talib
    print('✅ TA-Lib available') 
except ImportError:
    print('⚠️ TA-Lib not available (using pandas-ta)')
"
```

## 🚀 **Quick Start After Installation**

```bash
# Test the system works
./quick_test.sh

# Run a minimal evaluation
./run_ml_evaluation.sh --coins 5 --algorithms fast --tuning quick

# Run full evaluation (if all dependencies installed)
./run_ml_evaluation.sh --coins 20 --algorithms all --tuning adaptive
```

## ⚠️ **Troubleshooting**

### Error: "cannot find -lta-lib"
- **Solution**: Install system TA-Lib library first (see manual installation above)
- **Alternative**: Use `./install_dependencies.sh no-compile` to skip TA-Lib

### Error: "Microsoft Visual C++ 14.0 is required" (Windows)
- **Solution**: Install Visual Studio Build Tools
- **Alternative**: Use `./install_dependencies.sh no-compile`

### Error: "Failed building wheel for xgboost"
- **Solution**: Install pre-compiled version: `pip install --pre xgboost`
- **Alternative**: Use `./install_dependencies.sh minimal`

### Low disk space
- **Solution**: Use minimal installation: `./install_dependencies.sh minimal`

## 🎯 **Recommended Installation Path**

1. **Try quick setup first:**
   ```bash
   ./install_dependencies.sh no-compile
   ```

2. **If you need full TA-Lib features:**
   ```bash
   ./install_dependencies.sh full
   ```

3. **If you just want to test:**
   ```bash
   pip install -r requirements-core.txt
   ./quick_test.sh
   ```

## 📊 **What Works With Each Installation Level**

| Feature | Core | No-Compile | Full |
|---------|------|------------|------|
| Basic ML (RandomForest) | ✅ | ✅ | ✅ |
| Hyperparameter Tuning | ✅ | ✅ | ✅ |
| Technical Indicators | Basic | ✅ | ✅ |
| XGBoost | ❌ | ✅ | ✅ |
| TA-Lib Indicators | ❌ | ❌ | ✅ |
| Deep Learning | ❌ | ❌ | ✅ |

## 💡 **Pro Tips**

- **Start with "no-compile"** - gets you 90% of functionality without compilation issues
- **Use virtual environment** - keeps your system clean
- **Test incrementally** - install core first, then add advanced features
- **Check logs** - the system provides clear error messages for missing features

The system is designed to work at any level - you can always add more dependencies later!