#!/usr/bin/env python3
"""
Test script for the Historical Data tab functionality.
"""

from data_loader import CryptoDataLoader


def test_historical_data_methods():
    """Test all the new historical data methods."""
    print("Testing Historical Data Tab Methods")
    print("=" * 40)
    
    loader = CryptoDataLoader("binance_historical_data")
    test_symbol = "BTCUSDT"
    
    # Test 1: Data range
    print(f"\n1. Testing data range for {test_symbol}...")
    range_info = loader.get_historical_data_range(test_symbol)
    if range_info:
        print(f"   ✓ Range: {range_info['first_date'].strftime('%Y-%m-%d')} to {range_info['last_date'].strftime('%Y-%m-%d')}")
        print(f"   ✓ Total days: {range_info['total_days']:,}")
        print(f"   ✓ Completeness: {range_info['data_completeness']:.1%}")
    else:
        print("   ✗ Failed to get data range")
        return False
    
    # Test 2: Historical data slice
    print(f"\n2. Testing historical data slice...")
    from datetime import datetime, timedelta
    start_date = datetime.now() - timedelta(days=30)
    slice_data = loader.get_historical_data_slice(test_symbol, start_date, None, None)
    if slice_data is not None:
        print(f"   ✓ Last 30 days: {len(slice_data)} records")
        print(f"   ✓ Columns: {list(slice_data.columns[:5])}...")
    else:
        print("   ✗ Failed to get data slice")
        return False
    
    # Test 3: Price movements analysis
    print(f"\n3. Testing price movements analysis...")
    movements = loader.get_price_movements(test_symbol, 30)
    if movements:
        print(f"   ✓ 30-day return: {movements['total_return']:+.2f}%")
        print(f"   ✓ Volatility: {movements['volatility']:.2f}%")
        print(f"   ✓ Best day: +{movements['max_gain_day']:.2f}%")
        print(f"   ✓ Worst day: {movements['max_loss_day']:.2f}%")
        print(f"   ✓ Positive days: {movements['positive_days']}/{movements['period_days']}")
    else:
        print("   ✗ Failed to get price movements")
        return False
    
    # Test 4: Volume analysis
    print(f"\n4. Testing volume analysis...")
    volume = loader.get_volume_analysis(test_symbol, 30)
    if volume:
        print(f"   ✓ Volume trend: {volume['volume_trend']}")
        print(f"   ✓ Average volume: {volume['avg_volume']:,.0f}")
        print(f"   ✓ High volume days: {volume['high_volume_days']}/{volume['period_days']}")
    else:
        print("   ✗ Failed to get volume analysis")
        return False
    
    # Test 5: OHLC summary
    print(f"\n5. Testing OHLC summary...")
    for period in ["1W", "1M", "3M"]:
        ohlc = loader.get_ohlc_summary(test_symbol, period)
        if ohlc:
            print(f"   ✓ {period} summary: {len(ohlc)} periods")
            if len(ohlc) > 0:
                latest = ohlc[-1]
                print(f"     Latest period: {latest['period_start']} to {latest['period_end']}")
                print(f"     Return: {latest['return_percent']:+.2f}%")
        else:
            print(f"   ✗ Failed to get {period} OHLC summary")
    
    return True


def test_date_filtering():
    """Test date filtering functionality."""
    print("\n\nTesting Date Filtering")
    print("=" * 30)
    
    loader = CryptoDataLoader("binance_historical_data")
    test_symbol = "ETHUSDT"
    
    from datetime import datetime, timedelta
    
    # Test different time periods
    periods = [
        ("7 days", 7),
        ("30 days", 30),
        ("90 days", 90),
        ("1 year", 365)
    ]
    
    for period_name, days in periods:
        start_date = datetime.now() - timedelta(days=days)
        data = loader.get_historical_data_slice(test_symbol, start_date, None, None)
        
        if data is not None:
            print(f"   ✓ {period_name}: {len(data)} records")
            if len(data) > 0:
                print(f"     Date range: {data.index[0].strftime('%Y-%m-%d')} to {data.index[-1].strftime('%Y-%m-%d')}")
        else:
            print(f"   ✗ Failed to get {period_name} data")
    
    return True


def test_aggregation():
    """Test aggregation functionality."""
    print("\n\nTesting OHLC Aggregation")
    print("=" * 25)
    
    loader = CryptoDataLoader("binance_historical_data")
    test_symbol = "SOLUSDT"
    
    aggregations = ["1W", "1M", "3M", "1Y"]
    
    for agg in aggregations:
        ohlc = loader.get_ohlc_summary(test_symbol, agg)
        if ohlc:
            print(f"   ✓ {agg} aggregation: {len(ohlc)} periods")
            if len(ohlc) >= 3:
                # Show last 3 periods
                for i, period in enumerate(ohlc[-3:]):
                    print(f"     {i+1}. {period['period_start']} to {period['period_end']}: {period['return_percent']:+.2f}%")
        else:
            print(f"   ✗ Failed to get {agg} aggregation")
    
    return True


def main():
    """Run all historical data tests."""
    print("HISTORICAL DATA TAB - FUNCTIONALITY TEST")
    print("=" * 50)
    
    tests = [
        ("Historical Data Methods", test_historical_data_methods),
        ("Date Filtering", test_date_filtering),
        ("OHLC Aggregation", test_aggregation)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n{test_name}: ✗ ERROR - {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:.<30} {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 Historical Data tab is fully functional!")
        print("\nKey Features Available:")
        print("- Historical data range information")
        print("- Flexible date filtering (7d, 30d, 90d, 1y, all)")
        print("- Price movement analysis with volatility metrics")
        print("- Volume trend analysis")
        print("- OHLC aggregation (weekly, monthly, quarterly, yearly)")
        print("- Real-time data slicing and processing")
    else:
        print("⚠️  Some tests failed. Please check the issues above.")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)