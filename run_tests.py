#!/usr/bin/env python3
"""
Test runner for Crypto Algorithmic Trading Library

Runs all unit tests and provides comprehensive test results and coverage information.
"""

import unittest
import sys
import os
import time
from io import StringIO

# Add the project root to the Python path
sys.path.insert(0, '/home/fiod/crypto')

def run_all_tests():
    """Run all unit tests and return results."""
    
    print("="*80)
    print("CRYPTO ALGORITHMIC TRADING LIBRARY - UNIT TESTS")
    print("="*80)
    print()
    
    # Discover and run all tests
    test_loader = unittest.TestLoader()
    test_suite = test_loader.discover('tests', pattern='test_*.py')
    
    # Create a test runner with detailed output
    stream = StringIO()
    runner = unittest.TextTestRunner(
        stream=stream,
        verbosity=2,
        buffer=True,
        failfast=False
    )
    
    # Run tests and capture timing
    start_time = time.time()
    result = runner.run(test_suite)
    end_time = time.time()
    
    # Get the output
    test_output = stream.getvalue()
    
    # Print results
    print("TEST EXECUTION SUMMARY")
    print("-" * 40)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped) if hasattr(result, 'skipped') else 0}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    print(f"Execution time: {end_time - start_time:.2f} seconds")
    print()
    
    # Print detailed output if there are failures or errors
    if result.failures or result.errors:
        print("DETAILED TEST OUTPUT")
        print("-" * 40)
        print(test_output)
        print()
    
    # Print failures
    if result.failures:
        print("FAILURES")
        print("-" * 40)
        for test, traceback in result.failures:
            print(f"FAIL: {test}")
            print(traceback)
            print()
    
    # Print errors
    if result.errors:
        print("ERRORS")
        print("-" * 40)
        for test, traceback in result.errors:
            print(f"ERROR: {test}")
            print(traceback)
            print()
    
    # Summary by test module
    print("TEST RESULTS BY MODULE")
    print("-" * 40)
    
    test_modules = {}
    for test in result.testsRun:
        if hasattr(test, '_testMethodName'):
            module_name = test.__class__.__module__
            if module_name not in test_modules:
                test_modules[module_name] = {'total': 0, 'passed': 0}
            test_modules[module_name]['total'] += 1
    
    # Count passed tests (total - failures - errors for each module)
    for test, _ in result.failures + result.errors:
        module_name = test.__class__.__module__ if hasattr(test, '__class__') else 'unknown'
        if module_name in test_modules:
            # Failures and errors are already not counted in passed
            pass
    
    # Calculate passed tests
    for module in test_modules:
        module_failures = sum(1 for test, _ in result.failures if hasattr(test, '__class__') and test.__class__.__module__ == module)
        module_errors = sum(1 for test, _ in result.errors if hasattr(test, '__class__') and test.__class__.__module__ == module)
        test_modules[module]['passed'] = test_modules[module]['total'] - module_failures - module_errors
    
    # Print module results
    for module, stats in sorted(test_modules.items()):
        success_rate = (stats['passed'] / stats['total'] * 100) if stats['total'] > 0 else 0
        print(f"{module:<30} {stats['passed']:>3}/{stats['total']:<3} ({success_rate:>5.1f}%)")
    
    print()
    
    # Overall result
    if result.wasSuccessful():
        print("🎉 ALL TESTS PASSED! 🎉")
        print("The crypto algorithmic trading library is functioning correctly.")
    else:
        print("❌ SOME TESTS FAILED")
        print("Please review the failures and errors above.")
    
    print()
    print("="*80)
    
    return result.wasSuccessful()


def test_individual_modules():
    """Test individual modules to identify any import issues."""
    
    print("TESTING MODULE IMPORTS")
    print("-" * 40)
    
    modules_to_test = [
        ('crypto_algo_trading.data_loader', 'DataLoader'),
        ('crypto_algo_trading.indicators', 'TechnicalIndicators'),
        ('crypto_algo_trading.strategies', 'TrendFollowingStrategy'),
        ('crypto_algo_trading.backtesting', 'BacktestingEngine'),
        ('crypto_algo_trading.risk_management', 'RiskManager'),
        ('crypto_algo_trading.performance', 'PerformanceAnalyzer'),
    ]
    
    for module_name, class_name in modules_to_test:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            print(f"✓ {module_name}.{class_name}")
        except Exception as e:
            print(f"✗ {module_name}.{class_name}: {e}")
    
    print()


def test_dependencies():
    """Test that all required dependencies are available."""
    
    print("TESTING DEPENDENCIES")
    print("-" * 40)
    
    dependencies = [
        'pandas',
        'numpy',
        'scipy',
        'sklearn',
        'matplotlib',
        'seaborn'
    ]
    
    optional_dependencies = [
        'talib',
        'pandas_ta'
    ]
    
    # Test required dependencies
    for dep in dependencies:
        try:
            __import__(dep)
            print(f"✓ {dep}")
        except ImportError:
            print(f"✗ {dep} (REQUIRED)")
    
    # Test optional dependencies
    for dep in optional_dependencies:
        try:
            __import__(dep)
            print(f"✓ {dep} (optional)")
        except ImportError:
            print(f"? {dep} (optional, fallback available)")
    
    print()


if __name__ == '__main__':
    # Test dependencies first
    test_dependencies()
    
    # Test module imports
    test_individual_modules()
    
    # Run all unit tests
    success = run_all_tests()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)