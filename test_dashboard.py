#!/usr/bin/env python3
"""
Test script for the cryptocurrency dashboard.

This script tests the data loader and dashboard components without starting the full UI.
"""

import asyncio
from data_loader import CryptoDataLoader
import json


def test_data_loader():
    """Test the data loader functionality."""
    print("Testing CryptoDataLoader...")
    
    # Initialize data loader
    loader = CryptoDataLoader("binance_historical_data")
    
    # Test download summary
    print("\n1. Testing download summary...")
    summary = loader.get_download_summary()
    if summary:
        print(f"   ✓ Found {summary['successful_downloads']} successful downloads")
        print(f"   ✓ Total duration: {summary['duration_seconds']:.2f} seconds")
    else:
        print("   ✗ No download summary found")
        return False
    
    # Test available symbols
    print("\n2. Testing available symbols...")
    symbols = loader.get_available_symbols()
    print(f"   ✓ Found {len(symbols)} available symbols")
    print(f"   ✓ First 5 symbols: {symbols[:5]}")
    
    # Test symbol data loading
    print("\n3. Testing symbol data loading...")
    if symbols:
        test_symbol = symbols[0]  # Test with first symbol
        data = loader.load_symbol_data(test_symbol)
        if data:
            print(f"   ✓ Loaded data for {test_symbol}")
            print(f"   ✓ Records: {data.get('total_records', 0)}")
            print(f"   ✓ Current price: ${data.get('current_price', 0):,.2f}")
        else:
            print(f"   ✗ Failed to load data for {test_symbol}")
            return False
    
    # Test DataFrame loading
    print("\n4. Testing DataFrame loading...")
    if symbols:
        df = loader.load_symbol_dataframe(test_symbol)
        if df is not None:
            print(f"   ✓ Loaded DataFrame for {test_symbol}")
            print(f"   ✓ Shape: {df.shape}")
            print(f"   ✓ Columns: {list(df.columns)}")
        else:
            print(f"   ✗ Failed to load DataFrame for {test_symbol}")
            return False
    
    # Test market overview
    print("\n5. Testing market overview...")
    overview = loader.get_market_overview()
    if overview:
        print(f"   ✓ Generated market overview")
        print(f"   ✓ Total symbols: {overview.get('total_symbols', 0)}")
        print(f"   ✓ Market data count: {len(overview.get('market_data', []))}")
        print(f"   ✓ Top gainers: {len(overview.get('top_gainers', []))}")
        print(f"   ✓ Top losers: {len(overview.get('top_losers', []))}")
    else:
        print("   ✗ Failed to generate market overview")
        return False
    
    # Test symbol statistics
    print("\n6. Testing symbol statistics...")
    if symbols:
        stats = loader.get_symbol_statistics(test_symbol)
        if stats:
            print(f"   ✓ Generated statistics for {test_symbol}")
            print(f"   ✓ Price stats available: {'price_stats' in stats}")
            print(f"   ✓ Volume stats available: {'volume_stats' in stats}")
        else:
            print(f"   ✗ Failed to generate statistics for {test_symbol}")
            return False
    
    # Test search functionality
    print("\n7. Testing search functionality...")
    search_results = loader.search_symbols("BTC")
    print(f"   ✓ Search for 'BTC' returned {len(search_results)} results")
    if search_results:
        print(f"   ✓ First result: {search_results[0].get('symbol', 'N/A')}")
    
    # Test data validation
    print("\n8. Testing data validation...")
    validation = loader.validate_data_integrity()
    print(f"   ✓ Validation complete")
    print(f"   ✓ Valid symbols: {validation['valid_symbols']}/{validation['total_symbols']}")
    print(f"   ✓ Missing files: {len(validation['missing_files'])}")
    print(f"   ✓ Data issues: {len(validation['data_issues'])}")
    
    return True


def test_price_chart_data():
    """Test price chart data functionality."""
    print("Testing price chart data...")
    
    loader = CryptoDataLoader("binance_historical_data")
    symbols = loader.get_available_symbols()
    
    if not symbols:
        print("   ✗ No symbols available for testing")
        return False
    
    test_symbol = symbols[0]
    
    # Test different time ranges
    for days in [7, 30, None]:  # Last 7 days, 30 days, all data
        chart_data = loader.get_price_data_for_chart(test_symbol, days)
        if chart_data is not None:
            days_str = f"{days} days" if days else "all data"
            print(f"   ✓ Chart data for {test_symbol} ({days_str}): {len(chart_data)} records")
        else:
            print(f"   ✗ Failed to get chart data for {test_symbol}")
            return False
    
    return True


def test_correlation_analysis():
    """Test correlation analysis functionality."""
    print("Testing correlation analysis...")
    
    loader = CryptoDataLoader("binance_historical_data")
    symbols = loader.get_available_symbols()
    
    if len(symbols) < 3:
        print("   ✗ Not enough symbols for correlation analysis")
        return False
    
    # Test correlation with top 5 symbols
    test_symbols = symbols[:5]
    correlation_matrix = loader.get_correlation_matrix(test_symbols, days=30)
    
    if correlation_matrix is not None:
        print(f"   ✓ Correlation matrix generated for {len(test_symbols)} symbols")
        print(f"   ✓ Matrix shape: {correlation_matrix.shape}")
        
        # Show a sample correlation
        if len(correlation_matrix) >= 2:
            symbol1, symbol2 = correlation_matrix.index[0], correlation_matrix.index[1]
            corr_value = correlation_matrix.loc[symbol1, symbol2]
            print(f"   ✓ Sample correlation ({symbol1} vs {symbol2}): {corr_value:.3f}")
    else:
        print("   ✗ Failed to generate correlation matrix")
        return False
    
    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("CRYPTOCURRENCY DASHBOARD TEST SUITE")
    print("=" * 60)
    
    tests = [
        ("Data Loader", test_data_loader),
        ("Price Chart Data", test_price_chart_data),
        ("Correlation Analysis", test_correlation_analysis)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{test_name.upper()}")
        print("-" * 40)
        
        try:
            result = test_func()
            results.append((test_name, result))
            status = "✓ PASSED" if result else "✗ FAILED"
            print(f"\n{test_name}: {status}")
        except Exception as e:
            print(f"\n{test_name}: ✗ ERROR - {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:.<30} {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Dashboard is ready to use.")
        print("\nTo run the dashboard:")
        print("  python crypto_dashboard.py")
    else:
        print("⚠️  Some tests failed. Please check the issues above.")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)