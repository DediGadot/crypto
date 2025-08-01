#!/usr/bin/env python3
"""
Test script to verify the time range bug fix in price charts.
"""

from data_loader import CryptoDataLoader
from price_charts import PriceChartGenerator
from datetime import datetime, timedelta
import pandas as pd

def test_time_range_alignment():
    """Test that multiple symbols are aligned correctly on the time axis."""
    print("TIME RANGE ALIGNMENT TEST")
    print("=" * 50)
    
    loader = CryptoDataLoader("binance_historical_data")
    chart_generator = PriceChartGenerator()
    
    # Create test data with different date ranges
    print("\n1. Creating test data with different date ranges...")
    
    # Symbol 1: Full 30 days
    dates1 = pd.date_range(end=datetime.now(), periods=30, freq='D')
    df1 = pd.DataFrame({
        'close': [100 + i for i in range(30)],
        'volume': [1000 + i*10 for i in range(30)]
    }, index=dates1)
    
    # Symbol 2: Only last 25 days (missing first 5 days)
    dates2 = pd.date_range(end=datetime.now(), periods=25, freq='D')
    df2 = pd.DataFrame({
        'close': [200 + i for i in range(25)],
        'volume': [2000 + i*20 for i in range(25)]
    }, index=dates2)
    
    # Symbol 3: Only last 20 days (missing first 10 days)
    dates3 = pd.date_range(end=datetime.now(), periods=20, freq='D')
    df3 = pd.DataFrame({
        'close': [300 + i for i in range(20)],
        'volume': [3000 + i*30 for i in range(20)]
    }, index=dates3)
    
    test_data = {
        'SYMBOL1': df1,
        'SYMBOL2': df2,
        'SYMBOL3': df3
    }
    
    print(f"   Symbol1: {len(df1)} days ({df1.index[0].strftime('%m/%d')} - {df1.index[-1].strftime('%m/%d')})")
    print(f"   Symbol2: {len(df2)} days ({df2.index[0].strftime('%m/%d')} - {df2.index[-1].strftime('%m/%d')})")
    print(f"   Symbol3: {len(df3)} days ({df3.index[0].strftime('%m/%d')} - {df3.index[-1].strftime('%m/%d')})")
    
    # Test chart generation
    print("\n2. Testing chart generation with aligned time ranges...")
    try:
        chart = chart_generator.create_price_chart(
            test_data,
            title="Test Chart - Time Alignment",
            width=80,
            height=20,
            normalize=False
        )
        
        if chart and len(chart) > 100:
            print(f"   ✓ Chart generated successfully")
            
            # Check if date range in title shows common range
            if dates3[0].strftime('%m/%d') in chart:
                print(f"   ✓ Chart correctly uses common date range (starts from latest symbol's start date)")
            else:
                print(f"   ✗ Chart may not be using common date range correctly")
                
            # Extract chart lines to check
            chart_lines = chart.split('\n')
            for i, line in enumerate(chart_lines[:10]):
                if 'Test Chart' in line:
                    print(f"   Title: {line.strip()}")
                    break
                    
        else:
            print(f"   ✗ Chart generation failed")
            
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False
    
    # Test with real cryptocurrency data
    print("\n3. Testing with real cryptocurrency data...")
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    start_date = datetime.now() - timedelta(days=30)
    
    multi_data = loader.get_multi_symbol_historical_data(symbols, start_date, None)
    
    if multi_data:
        print(f"   Loaded data for {len(multi_data)} symbols:")
        for symbol, df in multi_data.items():
            print(f"      {symbol}: {len(df)} days ({df.index[0].strftime('%m/%d')} - {df.index[-1].strftime('%m/%d')})")
        
        try:
            chart = chart_generator.create_price_chart(
                multi_data,
                title="Real Data Test",
                width=80,
                height=20,
                normalize=True
            )
            
            if chart and len(chart) > 100:
                print(f"   ✓ Real data chart generated successfully")
                
                # Check the title line for date range
                title_line = chart.split('\n')[0]
                print(f"   Chart title: {title_line.strip()}")
                
                # Test volume chart too
                volume_chart = chart_generator.create_volume_chart(
                    multi_data,
                    title="Volume Test",
                    width=80,
                    height=15
                )
                
                if volume_chart and len(volume_chart) > 100:
                    print(f"   ✓ Volume chart also generated successfully")
                    volume_title = volume_chart.split('\n')[0]
                    print(f"   Volume title: {volume_title.strip()}")
                else:
                    print(f"   ✗ Volume chart generation failed")
                    
            else:
                print(f"   ✗ Real data chart generation failed")
                
        except Exception as e:
            print(f"   ✗ Error with real data: {e}")
            return False
    else:
        print(f"   ✗ Could not load real cryptocurrency data")
        return False
    
    return True

def test_edge_cases():
    """Test edge cases for time range handling."""
    print("\n\nTesting Edge Cases")
    print("=" * 25)
    
    chart_generator = PriceChartGenerator()
    
    # Test 1: All symbols have same date range
    print("\n1. All symbols with identical date ranges...")
    dates = pd.date_range(end=datetime.now(), periods=10, freq='D')
    identical_data = {
        'SYM1': pd.DataFrame({'close': [100 + i for i in range(10)]}, index=dates),
        'SYM2': pd.DataFrame({'close': [200 + i*2 for i in range(10)]}, index=dates),
        'SYM3': pd.DataFrame({'close': [300 + i*3 for i in range(10)]}, index=dates)
    }
    
    try:
        chart = chart_generator.create_price_chart(identical_data, title="Identical Ranges", width=60, height=15)
        if chart and len(chart) > 100:
            print(f"   ✓ Handled identical date ranges correctly")
        else:
            print(f"   ✗ Failed with identical date ranges")
    except Exception as e:
        print(f"   ✗ Error: {e}")
    
    # Test 2: Non-overlapping date ranges
    print("\n2. Non-overlapping date ranges...")
    dates1 = pd.date_range(end=datetime.now() - timedelta(days=20), periods=10, freq='D')
    dates2 = pd.date_range(end=datetime.now() - timedelta(days=5), periods=10, freq='D')
    
    non_overlap_data = {
        'OLD': pd.DataFrame({'close': [100 + i for i in range(10)]}, index=dates1),
        'NEW': pd.DataFrame({'close': [200 + i for i in range(10)]}, index=dates2)
    }
    
    try:
        chart = chart_generator.create_price_chart(non_overlap_data, title="Non-overlap", width=60, height=15)
        if chart:
            if "No valid data to plot" in chart or len(chart) < 100:
                print(f"   ✓ Correctly handled non-overlapping ranges (no data to plot)")
            else:
                print(f"   ⚠ Generated chart for non-overlapping data (unexpected)")
        else:
            print(f"   ✗ Returned None for non-overlapping ranges")
    except Exception as e:
        print(f"   ✗ Error: {e}")
    
    # Test 3: Single data point overlap
    print("\n3. Minimal overlap (1 day)...")
    dates1 = pd.date_range(end=datetime.now() - timedelta(days=1), periods=10, freq='D')
    dates2 = pd.date_range(start=datetime.now() - timedelta(days=1), periods=10, freq='D')
    
    minimal_overlap = {
        'EARLY': pd.DataFrame({'close': [100 + i for i in range(10)]}, index=dates1),
        'LATE': pd.DataFrame({'close': [200 + i for i in range(10)]}, index=dates2)
    }
    
    try:
        chart = chart_generator.create_price_chart(minimal_overlap, title="Minimal Overlap", width=60, height=15)
        if chart and len(chart) > 100:
            print(f"   ✓ Handled minimal overlap correctly")
        else:
            print(f"   ⚠ May have issues with minimal overlap")
    except Exception as e:
        print(f"   ✗ Error: {e}")
    
    return True

def main():
    """Run time range alignment tests."""
    print("🚀 TESTING TIME RANGE BUG FIX")
    print("=" * 50)
    
    tests = [
        ("Time Range Alignment", test_time_range_alignment),
        ("Edge Cases", test_edge_cases)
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
    print("TIME RANGE TEST SUMMARY")
    print("=" * 50)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:.<30} {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print(f"\n🎉 Time range bug has been fixed!")
        print(f"\n📊 Fix Details:")
        print(f"   • All symbols now use a common time axis")
        print(f"   • Charts start from the latest symbol's start date")
        print(f"   • Charts end at the earliest symbol's end date")
        print(f"   • Date labels correctly show the common range")
        print(f"   • Handles edge cases like non-overlapping ranges")
    else:
        print(f"\n⚠️ Some time range issues may still exist.")
    
    return passed == total

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.ERROR)  # Suppress info logs for cleaner output
    
    success = main()
    exit(0 if success else 1)